import math
import torch
from torch_structure.data.data import StructData


def edges_by_position(data):

    positions = data.expansion_position.view(-1)
    forward = data.directed_mask.view(-1)
    return sorted(sorted(positions[pair].tolist()) for pair in data.edge_index[:, forward].t())


def test_delete_nodes_removes_nodes_and_their_edges():

    data = StructData(node_attrs={"coords": torch.empty((0, 3), dtype=torch.float)}, edge_attrs={"force": torch.empty((0, 1), dtype=torch.float)})
    data.add_nodes(coords=torch.tensor([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [3., 0., 0.]]))
    data.add_edges(edge_indices=torch.tensor([[0, 1, 2, 0], [1, 2, 3, 2]]), force=torch.tensor([[1.], [2.], [3.], [4.]]))

    mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    mask[1] = True
    data.delete_nodes(mask)

    forward = data.directed_mask.view(-1)

    assert data.num_nodes == 3
    assert data.coords[:, 0].tolist() == [0., 2., 3.]
    assert sorted(zip(data.edge_index[:, forward].t().tolist(), data.force[forward].view(-1).tolist())) == [([0, 1], 4.), ([1, 2], 3.)]
    assert torch.equal(data.edge_index[:, data.reciprocal_edge.view(-1)], data.edge_index.flip(0))


def test_pattern_calls_skip_deleted_copy():

    data = StructData(node_attrs={"coords": torch.empty((0, 3), dtype=torch.float)}, edge_attrs={"force": torch.empty((0, 1), dtype=torch.float)})
    data.add_patterns({"ring": data.create_rotational_pattern(6)})
    data.add_nodes_by_pattern(pattern="ring", coords=torch.tensor([[1., 0., 0.]]))

    mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    mask[3] = True
    data.delete_nodes(mask)

    data.add_edges_by_pattern(edge_indices=torch.tensor([[0], [1]]), force=torch.tensor([[1.]]))

    mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    mask[0] = True
    data.set_node_attr_by_pattern("coords", mask, torch.tensor([[2., 0., 0.]]))

    positions = data.expansion_position.view(-1)
    angles = positions * math.pi / 3

    assert positions.tolist() == [0, 1, 2, 4, 5]
    assert edges_by_position(data) == [[0, 1], [0, 5], [1, 2], [4, 5]]
    assert torch.allclose(data.coords, torch.stack([2 * torch.cos(angles), 2 * torch.sin(angles), torch.zeros(5)], dim=1), atol=1e-6)


def test_deleting_a_node_on_a_mirror_plane_deletes_both_its_positions():

    data = StructData(node_attrs={"coords": torch.empty((0, 3), dtype=torch.float)}, edge_attrs={"force": torch.empty((0, 1), dtype=torch.float)})
    x = torch.tensor([1., 0., 0.])
    data.add_patterns({"row": data.nest_patterns([data.create_translational_pattern(4, x), data.create_mirror_pattern(normal=x)])})
    data.add_nodes_by_pattern(pattern="row", coords=torch.tensor([[0., 0., 0.]]))

    mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    mask[0] = True
    data.delete_nodes(mask)

    data.add_edges_by_pattern(edge_indices=torch.tensor([[0], [1]]), force=torch.tensor([[1.]]))

    assert data.expansion_position.view(-1).tolist() == [1, 2, 3, 5, 6, 7]
    assert edges_by_position(data) == [[1, 2], [2, 3], [5, 6], [6, 7]]
