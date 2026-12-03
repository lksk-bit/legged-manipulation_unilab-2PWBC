"""Task sensors backed by the MotrixSim 1.0 contact and actuator solver."""

from __future__ import annotations

import numpy as np
import torch


def _tensor(array):
    return torch.from_dlpack(array)


def _struct_words(warp, array):
    """View a Warp struct allocation as FP32 words without copying it."""
    dtype = np.dtype(array.dtype.numpy_dtype())
    if dtype.itemsize % 4:
        raise RuntimeError(f"Unexpected MotrixSim GPU struct alignment: {dtype}")
    count = dtype.itemsize // 4
    view = warp.array(
        ptr=array.ptr, dtype=warp.float32, device=array.device,
        shape=(*array.shape, count),
    )
    words = _tensor(view)
    offsets = {name: offset // 4 for name, (_, offset) in dtype.fields.items()}
    return words, offsets


class MtxWarpSensors:
    """Expose physical normal contact loads and actuator efforts as task sensors.

    The pinned MotrixSim SDK's public GPU sensor API exposes contact flags but
    not these measurements. Its global solver publishes ordered contact
    records, non-contact rows followed by contact rows, and impulse lambdas.
    Normal force is the solved normal impulse divided by the physics timestep.
    """

    def __init__(self, backend, declarations, dt):
        self.backend = backend
        model, data = backend._model, backend._data
        warp = backend._deps.warp
        self.device = backend._device
        self.dt = dt
        self.widths = {name: (3 if kind == "contact" else 1) for name, (kind, _) in declarations.items()}
        self.values = {
            name: torch.zeros((backend.num_envs, width), device=self.device)
            for name, width in self.widths.items()
        }
        domains = data.low.domains
        collision = domains["rigid_collision"]
        solver = domains["solver"]
        if solver.uses_island_solver_layout:
            raise RuntimeError("SharedWM MtxWarp sensors require the Motrix global constraint layout")
        self.contact_words, fields = _struct_words(warp, collision.contacts)
        self.normal = self.contact_words[..., fields["normal"]:fields["normal"] + 3]
        self.point = self.contact_words[..., fields["point"]:fields["point"] + 3]
        pair = fields["pair_index"]
        self.pair = self.contact_words.view(torch.int32)[..., pair:pair + 2]
        self.contact_count = _tensor(collision.contact_count)
        self.contact_columns = torch.arange(self.pair.shape[1], device=self.device)
        self.lambdas = _tensor(solver.constraint_lambdas.unilateral)
        constraints = domains["constraints"].constraints.system_constraints.unilateral
        self.num_constraints = _tensor(constraints.num_constraints)
        self.lower = _tensor(constraints.lambda_lower_bound).view_as(self.lambdas)
        self.active = _tensor(constraints.is_active).view_as(self.lambdas)
        self.tangent_words, fields = _struct_words(warp, constraints.tangent_friction)
        self.tangent_active = self.tangent_words.view(torch.int32)[..., fields["active"]].view_as(self.lambdas)
        self.constraint_columns = torch.arange(self.lambdas.shape[1], device=self.device)

        actuators = model.low.actuator_model
        implicit = actuators.joint_implicit_actuators.ctrl_index.numpy()
        explicit = actuators.joint_explicit_actuators.ctrl_index.numpy()
        count = len(backend.get_actuator_names())
        order = np.concatenate((implicit, explicit))
        if len(implicit) != actuators.num_implicit_uni_actuators or not np.array_equal(np.sort(order), np.arange(count)):
            raise RuntimeError("SharedWM MtxWarp expects bounded or explicit single-joint actuators")
        self.implicit_count = len(implicit)
        self.actuator_columns = torch.tensor(np.argsort(order), device=self.device)
        self.explicit_forces = _tensor(domains["constraints"].constraints.explicit_dof_forces).reshape(backend.num_envs, -1)
        params = actuators.joint_actuator_params.numpy()
        params_by_ctrl = params[np.argsort(actuators.joint_actuator_ctrl_indices.numpy())]
        explicit_dofs = params_by_ctrl["dof_vel_index"][explicit].astype(np.int64)
        self.explicit_dofs = torch.tensor(explicit_dofs, device=self.device)
        ctrl_names = {name: i for i, name in enumerate(backend.get_actuator_names())}
        self.effort = {}
        self.contacts = {}
        self.touches = {}
        collider_links = _tensor(model.low.colliders.link_indices)
        link_ids = model.low.sites.sites.numpy()["parent_link_index"]
        for name, (kind, target) in declarations.items():
            if kind == "effort":
                self.effort[name] = ctrl_names[target]
            elif kind == "contact":
                left, right = (int(model.get_geom_index(geom)) for geom in target)
                lookup = torch.zeros((2, len(collider_links)), dtype=torch.bool, device=self.device)
                for row, geom in enumerate((left, right)):
                    ids = backend._geom_collider_indices[geom]
                    lookup[row, list(ids)] = True
                self.contacts[name] = lookup
            else:
                site_name, radius = target
                site = model.get_site(site_name)
                self.touches[name] = (
                    f"sharedwm_touch_pos_{name}", collider_links == int(link_ids[int(site.index)]), radius,
                )
        self.pending = False
        self.num_colliders = len(collider_links)

    def get(self, name):
        if self.pending:
            self._refresh()
        return self.values[name]

    def clear(self, env_ids):
        if self.pending and env_ids is not None:
            self._refresh()
        ids = slice(None) if env_ids is None else env_ids
        for value in self.values.values():
            value[ids] = 0
        self.pending = False

    def _refresh(self):
        # Position-actuator constraint impulses precede friction loss, joint
        # limits and contact impulses in the global unilateral layout.
        effort = torch.cat((
            self.lambdas[:, :self.implicit_count] / self.dt,
            self.explicit_forces.index_select(1, self.explicit_dofs),
        ), dim=1).index_select(1, self.actuator_columns)
        for name, column in self.effort.items():
            self.values[name].copy_(effort[:, column:column + 1])
        # Each rigid contact contributes one lower-bounded normal row. The
        # contact normals are the tail of the active non-tangent rows with
        # zero lower bound, since joint-limit normals are emitted first.
        normals = (
            (self.constraint_columns < self.num_constraints[:, None]) & self.active
            & (self.tangent_active == 0) & (self.lower == 0)
        )
        rank = normals.cumsum(dim=1) - normals.sum(dim=1, keepdim=True) + self.contact_count[:, None] - 1
        capacity = self.pair.shape[1]
        mapped = normals & (rank >= 0) & (rank < capacity)
        impulse = self.lambdas.new_zeros(self.pair.shape[:2]).scatter_add_(
            1, rank.clamp(0, capacity - 1), torch.where(mapped, self.lambdas, 0),
        )
        load = impulse.clamp_min(0) / self.dt
        valid = self.contact_columns < self.contact_count[:, None]
        a, b = self.pair.clamp(0, self.num_colliders - 1).long().unbind(-1)
        force = torch.where(valid[..., None], self.normal * load[..., None], 0)
        for name, lookup in self.contacts.items():
            direct = lookup[0, a] & lookup[1, b]
            reverse = lookup[1, a] & lookup[0, b]
            direction = direct.float() - reverse.float()
            self.values[name].copy_((force * direction[..., None]).sum(1))
        for name, (sensor, colliders, radius) in self.touches.items():
            pos = self.backend.get_sensor_view(sensor, device=self.device)
            owns_a, owns_b = colliders[a], colliders[b]
            offset = pos[:, None] - self.point
            # Match MuJoCo's spherical touch zone, including reprojection
            # along the normal ray when the contact is outside the site.
            along = (offset * self.normal).sum(-1)
            along = torch.where(owns_b, along.clamp_max(0), along.clamp_min(0))
            distance_sq = (offset - along[..., None] * self.normal).square().sum(-1)
            touches = valid & (distance_sq <= radius * radius) & (owns_a | owns_b)
            self.values[name].copy_(torch.where(touches, load, 0).sum(1, keepdim=True))
        self.pending = False
