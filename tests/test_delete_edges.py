import pytest
import torch
from torch_structure.data.data import StructData


def build():

    data = StructData(node_attrs={"coords": torch.empty((0, 3), dtype=torch.float)}, edge_attrs={"force": torch.empty((0, 1), dtype=torch.float)})
    data.add_nodes(coords=torch.tensor([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [3., 0., 0.]]))
    data.add_edges(edge_indices=torch.tensor([[0, 1, 2, 0], [1, 2, 3, 2]]), force=torch.tensor([[1.], [2.], [3.], [4.]]))
    return data


def undirected_edges(data):

    forward = data.directed_mask.view(-1)
    return sorted(zip(data.edge_index[:, forward].t().tolist(), data.force[forward].view(-1).tolist()))


@pytest.mark.parametrize("src, dst", [(1, 2), (2, 1)])
def test_delete_edges_removes_both_directions_of_an_edge(src, dst):

    data = build()
    data.delete_edges((data.edge_index[0] == src) & (data.edge_index[1] == dst))

    assert data.edge_index.shape[1] == 6
    assert undirected_edges(data) == [([0, 1], 1.), ([0, 2], 4.), ([2, 3], 3.)]


def test_delete_edges_keeps_the_remaining_rows_paired():

    data = build()
    data.delete_edges(((data.edge_index[0] == 0) & (data.edge_index[1] == 1)) | ((data.edge_index[0] == 3) & (data.edge_index[1] == 2)))

    reciprocal = data.reciprocal_edge.view(-1)
    forward = data.directed_mask.view(-1)

    assert undirected_edges(data) == [([0, 2], 4.), ([1, 2], 2.)]
    assert torch.equal(data.edge_index[:, reciprocal], data.edge_index.flip(0))
    assert torch.equal(forward[reciprocal], ~forward)


def test_delete_edges_rejects_a_mask_of_the_wrong_length():

    data = build()

    with pytest.raises(ValueError, match="mask must have 8 entries, but has 5."):
        data.delete_edges(torch.zeros(5, dtype=torch.bool))
