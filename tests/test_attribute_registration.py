import pytest
import torch
from torch_structure.data.data import StructData
from torch_structure.loader import DataLoader


def test_declarations_by_empty_tensor_row_or_dtype():

    data = StructData(
        node_attrs={
            "coords": torch.empty((0, 3)),
            "load": torch.tensor([0., 0., -1.]),
            "group": torch.tensor(-1),
            "mass": torch.float64,
        },
    )

    assert data.metadata["node_attr_list"] == ["name", "coords", "load", "group"]
    assert data.load.shape == (0, 3)
    assert data.group.shape == (0, 1) and data.group.dtype == torch.long
    assert "mass" not in data

    data.add_nodes(coords=torch.zeros((2, 3)))
    data.add_node("A")

    assert torch.equal(data.load, torch.tensor([[0., 0., -1.]]).repeat(3, 1))
    assert torch.equal(data.group, torch.full((3, 1), -1))
    assert "mass" not in data

    data.add_nodes(coords=torch.zeros((1, 3)), mass=torch.tensor([[2]]))

    assert data.metadata["node_attr_list"] == ["name", "coords", "load", "group", "mass"]
    assert torch.equal(data.mass, torch.tensor([[0.], [0.], [0.], [2.]], dtype=torch.float64))


def test_undeclared_attributes_take_dtype_and_shape_from_their_first_values():

    data = StructData()
    data.add_nodes(coords=torch.zeros((2, 3)))

    data.add_nodes(coords=torch.zeros((1, 3)), group=torch.tensor([7]), frame=torch.ones((1, 2, 2), dtype=torch.float64))

    assert torch.equal(data.group, torch.tensor([0, 0, 7]))
    assert torch.equal(data.frame, torch.cat([torch.zeros((2, 2, 2)), torch.ones((1, 2, 2))]).double())

    data.add_nodes(coords=torch.zeros((1, 3)))

    assert torch.equal(data.group, torch.tensor([0, 0, 7, 0]))
    assert data.frame.shape == (4, 2, 2)


def test_add_node_and_add_edge_store_a_scalar_as_one_column():

    data = StructData()
    data.add_node("A", coords=[0., 0., 0.], mass=2.0)
    data.add_node("B", coords=[1., 0., 0.])
    data.add_edge("A", "B", force=3.0)

    assert torch.equal(data.mass, torch.tensor([[2.], [0.]]))
    assert torch.equal(data.force, torch.tensor([[3.], [3.]]))


def test_add_edges_uses_declared_rows_and_registers_new_attributes():

    data = StructData(edge_attrs={"force_density": torch.tensor(1.)})
    data.add_nodes(coords=torch.zeros((3, 3)))

    data.add_edges(edge_indices=torch.tensor([[0], [1]]))
    data.add_edges(edge_indices=torch.tensor([[1], [2]]), force_density=torch.tensor([[5.]]), stiffness=torch.tensor([[2.]]))

    assert data.metadata["edge_attr_list"] == ["force_density", "stiffness"]
    assert torch.equal(data.force_density, torch.tensor([[1.], [1.], [5.], [5.]]))
    assert torch.equal(data.stiffness, torch.tensor([[0.], [0.], [2.], [2.]]))


def test_dtype_comes_from_the_attribute_then_the_declaration_then_the_values():

    data = StructData(node_attrs={"coords": torch.empty((0, 3)), "mass": torch.float64}, edge_attrs={"force": torch.float64})

    data.add_nodes(coords=torch.zeros((1, 3), dtype=torch.float64), mass=torch.tensor([[1]]), count=torch.tensor([[3]]))

    assert data.coords.dtype == torch.float32
    assert data.mass.dtype == torch.float64
    assert data.count.dtype == torch.long

    data.add_nodes(coords=torch.ones((1, 3)), mass=torch.tensor([[2.5]]), count=torch.tensor([[1.7]]))
    data.add_node("A", coords=[2., 0., 0.], mass=1)
    data.add_node("B", coords=[3., 0., 0.])
    data.add_edge("A", "B", force=2)

    assert data.mass.dtype == torch.float64
    assert torch.equal(data.count, torch.tensor([[3], [1], [0], [0]]))
    assert data.force.dtype == torch.float64


def test_setters_take_the_declared_dtype():

    data = StructData(node_attrs={"mass": torch.float64}, edge_attrs={"force": torch.float64})
    data.add_nodes(coords=torch.zeros((2, 3)))
    data.add_edges(edge_indices=torch.tensor([[0], [1]]))

    node_mask = torch.zeros(2, dtype=torch.bool)
    node_mask[1] = True
    data.set_node_attr("mass", node_mask, torch.tensor([[3]]))

    edge_mask = torch.zeros(2, dtype=torch.bool)
    edge_mask[0] = True
    data.set_edge_attr("force", edge_mask, torch.tensor([[4]]))

    assert torch.equal(data.mass, torch.tensor([[0.], [3.]], dtype=torch.float64))
    assert torch.equal(data.force, torch.tensor([[4.], [4.]], dtype=torch.float64))


def test_pattern_adders_register_new_attributes():

    data = StructData()
    data.add_patterns({"rot4": data.create_rotational_pattern(4)})
    data.add_nodes(coords=torch.tensor([[0., 0., 1.]]))

    data.add_nodes_by_pattern(pattern="rot4", coords=torch.tensor([[1., 0., 0.]]), load=torch.tensor([[0., 0., -1.]]))
    data.add_edges_by_pattern(edge_indices=torch.tensor([[1], [2]]), force=torch.tensor([[2.]]))

    load_expected = torch.tensor([[0., 0., 0.]] + [[0., 0., -1.]] * 4)

    assert torch.equal(data.load, load_expected)
    assert torch.equal(data.force, torch.full((8, 1), 2.))


def test_setters_register_new_attributes():

    data = StructData(node_attrs={"load": torch.tensor([0., 0., -1.])})
    data.add_nodes(coords=torch.zeros((3, 3)))
    data.add_edges(edge_indices=torch.tensor([[0, 1], [1, 2]]))

    node_mask = torch.zeros(3, dtype=torch.bool)
    node_mask[1] = True
    data.set_node_attr("load", node_mask, torch.tensor([[0., 0., -5.]]))
    data.set_node_attr("is_support", node_mask, torch.tensor([[True]]))

    edge_mask = torch.zeros(4, dtype=torch.bool)
    edge_mask[0] = True
    data.set_edge_attr("force", edge_mask, torch.tensor([[4.]]))

    assert torch.equal(data.load, torch.tensor([[0., 0., -1.], [0., 0., -5.], [0., 0., -1.]]))
    assert torch.equal(data.is_support, torch.tensor([[False], [True], [False]]))
    assert torch.equal(data.force, torch.tensor([[4.], [0.], [4.], [0.]]))


def test_pattern_setters_register_new_attributes():

    data = StructData()
    data.add_patterns({"rot4": data.create_rotational_pattern(4)})
    data.add_nodes_by_pattern(pattern="rot4", coords=torch.tensor([[1., 0., 0.]]))
    data.add_edges_by_pattern(edge_indices=torch.tensor([[0], [1]]))

    node_mask = torch.zeros(4, dtype=torch.bool)
    node_mask[0] = True
    data.set_node_attr_by_pattern("load", node_mask, torch.tensor([[0., 0., -1.]]))

    edge_mask = torch.zeros(8, dtype=torch.bool)
    edge_mask[0] = True
    data.set_edge_attr_by_pattern("force", edge_mask, torch.tensor([[2.]]))

    assert torch.equal(data.load, torch.tensor([[0., 0., -1.]]).repeat(4, 1))
    assert torch.equal(data.force, torch.full((8, 1), 2.))

    data.set_node_attr_by_pattern("mass", torch.zeros(4, dtype=torch.bool), torch.empty((0, 1)))
    data.set_edge_attr_by_pattern("stiffness", torch.zeros(8, dtype=torch.bool), torch.empty((0, 1)))

    assert torch.equal(data.mass, torch.zeros((4, 1)))
    assert torch.equal(data.stiffness, torch.zeros((8, 1)))


def test_new_attribute_names_must_be_free():

    data = StructData(edge_attrs={"stiffness": torch.float}, graph_attrs={"span": torch.tensor(1.)})
    data.add_nodes(coords=torch.zeros((3, 3)))
    data.add_edges(edge_indices=torch.tensor([[0], [1]]), force=torch.tensor([[1.]]))

    node_mask = torch.zeros(3, dtype=torch.bool)
    node_mask[0] = True
    edge_mask = torch.zeros(2, dtype=torch.bool)
    edge_mask[0] = True

    with pytest.raises(ValueError, match="'force' is already an edge attribute, so it cannot be a node attribute"):
        data.add_nodes(coords=torch.zeros((1, 3)), force=torch.zeros((1, 1)))

    with pytest.raises(ValueError, match="'stiffness' is already an edge attribute, so it cannot be a node attribute"):
        data.set_node_attr("stiffness", node_mask, torch.tensor([[1.]]))

    with pytest.raises(ValueError, match="'coords' is already a node attribute, so it cannot be an edge attribute"):
        data.add_edges(edge_indices=torch.tensor([[1], [2]]), coords=torch.zeros((1, 3)))

    with pytest.raises(ValueError, match="'span' is reserved or already used by the graph"):
        data.set_node_attr("span", node_mask, torch.tensor([[1.]]))

    with pytest.raises(ValueError, match="'pattern_level' is reserved or already used by the graph"):
        data.add_nodes(coords=torch.zeros((1, 3)), pattern_level=torch.zeros((1, 1)))

    with pytest.raises(ValueError, match="'edge_index' is reserved or already used by the graph"):
        data.set_edge_attr("edge_index", edge_mask, torch.tensor([[1.]]))

    assert data.num_nodes == 3
    assert data.edge_index.shape[1] == 2
    assert data.metadata["node_attr_list"] == ["name", "coords"]
    assert data.metadata["edge_attr_list"] == ["force"]


def test_declared_names_must_be_free():

    with pytest.raises(ValueError, match="'force' is already a node attribute, so it cannot be an edge attribute"):
        StructData(node_attrs={"force": torch.float}, edge_attrs={"force": torch.empty((0, 1))})

    with pytest.raises(ValueError, match="'name' is already a node attribute, so it cannot be an edge attribute"):
        StructData(edge_attrs={"name": torch.long})

    with pytest.raises(ValueError, match="'span' is reserved or already used by the graph"):
        StructData(node_attrs={"span": torch.tensor(0.)}, graph_attrs={"span": torch.tensor(1.)})

    with pytest.raises(ValueError, match="'batch' is reserved or already used by the graph"):
        StructData(node_attrs={"batch": torch.long})


def test_rejected_calls_register_nothing():

    data = StructData(node_attrs={"load": torch.float64})
    data.add_patterns({"mirror": data.create_mirror_pattern(normal=torch.tensor([0., 1., 0.]))}, transform_attrs=["coords", "direction"])
    data.add_nodes_by_pattern(pattern="mirror", coords=torch.tensor([[1., 0., 0.]]))
    data.add_nodes(coords=torch.tensor([[2., 0., 0.]]))
    node_attr_list = list(data.metadata["node_attr_list"])

    with pytest.raises(ValueError, match="same length"):
        data.add_nodes(coords=torch.zeros((2, 3)), load=torch.zeros((1, 3)))

    with pytest.raises(ValueError, match="one row per masked node"):
        data.set_node_attr("load", torch.ones(2, dtype=torch.bool), torch.zeros((1, 3)))

    with pytest.raises(ValueError, match="merged into one node"):
        data.set_node_attr_by_pattern("direction", torch.tensor([True, False]), torch.tensor([[0., 1., 0.]]))

    with pytest.raises(ValueError, match="one row per edge"):
        data.add_edges(edge_indices=torch.tensor([[0], [1]]), force=torch.zeros((2, 1)))

    assert data.num_nodes == 2
    assert data.metadata["node_attr_list"] == node_attr_list
    assert data.metadata["edge_attr_list"] == []
    assert "load" not in data and "direction" not in data and "force" not in data

    data.add_nodes(coords=torch.zeros((1, 3)), load=torch.zeros((1, 3)))

    assert data.load.dtype == torch.float64


def test_clone_registers_separately():

    data = StructData(node_attrs={"mass": torch.float64})
    data.add_nodes(coords=torch.zeros((2, 3)))

    copy = data.clone()
    copy.add_nodes(coords=torch.ones((1, 3)), load=torch.tensor([[0., 0., -1.]]), mass=torch.tensor([[1.]]))

    data.add_nodes(coords=torch.ones((1, 3)))

    assert data.metadata["node_attr_list"] == ["name", "coords"]
    assert copy.metadata["node_attr_list"] == ["name", "coords", "load", "mass"]

    data.add_nodes(coords=torch.ones((1, 3)), mass=torch.tensor([[2.]], dtype=torch.float32))

    assert data.mass.dtype == torch.float64


def test_to_dtype_converts_declared_dtypes():

    data = StructData(node_attrs={"mass": torch.float32, "count": torch.long})

    converted = data.to_dtype(torch.float64)
    converted.add_nodes(mass=torch.tensor([[1.]]), count=torch.tensor([[2]]))
    data.add_nodes(mass=torch.tensor([[1.]], dtype=torch.float64))

    assert converted.mass.dtype == torch.float64
    assert converted.count.dtype == torch.long
    assert data.mass.dtype == torch.float32


def test_to_dtype_on_a_batch_with_declared_dtypes():

    def build():
        data = StructData(node_attrs={"mass": torch.float32})
        data.add_nodes(coords=torch.zeros((2, 3)))
        data.add_edges(edge_indices=torch.tensor([[0], [1]]), force_density=torch.ones((1, 1)))
        return data

    batch = next(iter(DataLoader([build(), build()], batch_size=2)))
    converted = batch.to_dtype(torch.float64)

    assert converted.coords.dtype == torch.float64


def test_constructor_rejects_default_attrs():

    with pytest.raises(TypeError, match="no longer takes default_attrs"):
        StructData(default_attrs={"load": torch.tensor([0., 0., -1.])})


def test_edgeless_structure_keeps_its_registration_through_from_dict():

    data = StructData(node_attrs={"mass": torch.float64}, graph_attrs={"span": torch.tensor(1.)})
    data.add_nodes(coords=torch.zeros((2, 3)))

    reloaded = StructData.from_dict(data.to_dict())

    assert reloaded.num_nodes == 2
    assert reloaded.metadata["node_attr_list"] == ["name", "coords"]
    assert torch.equal(reloaded.span, torch.tensor(1.))

    reloaded.add_nodes(coords=torch.ones((1, 3)), mass=torch.tensor([[1]]))

    assert reloaded.coords.shape == (3, 3)
    assert reloaded.mass.dtype == torch.float64
