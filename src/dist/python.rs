//! The bindings of `tpu_xfer.dist`: the pure values and builders of [`super`], taking and giving
//! JSON bytes, so that the Python values stay plain data and each rule is written once, here.

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde::de::DeserializeOwned;
use serde::Serialize;

use super::relay::{RelayInfo, RelayParams};
use super::{Chunks, Layout, PeerSpec, Read, Tree};
use crate::python::py_err;
use crate::Error;

pub(crate) fn decode<T: DeserializeOwned>(what: &str, json: &[u8]) -> Result<T, Error> {
    serde_json::from_slice(json).map_err(|e| Error::Invalid(format!("a {what}: {e}")))
}

pub(crate) fn encode<'py, T: Serialize>(py: Python<'py>, value: &T) -> Bound<'py, PyBytes> {
    PyBytes::new(py, &serde_json::to_vec(value).expect("a value encodes"))
}

fn layout_of(json: &[u8]) -> Result<Layout, Error> {
    let layout: Layout = decode("layout", json)?;
    layout.check()?;
    Ok(layout)
}

/// `value` of `kind` decoded and checked, and encoded again as this library writes it.
#[pyfunction]
fn dist_validate<'py>(py: Python<'py>, kind: &str, value: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    match kind {
        "chunks" => {
            let chunks: Chunks = decode(kind, value).map_err(py_err)?;
            chunks.check().map_err(py_err)?;
            Ok(encode(py, &chunks))
        }
        "peer" => Ok(encode(
            py,
            &decode::<PeerSpec>(kind, value).map_err(py_err)?,
        )),
        "tree" => {
            let tree: Tree = decode(kind, value).map_err(py_err)?;
            tree.check().map_err(py_err)?;
            Ok(encode(py, &tree))
        }
        "read" => Ok(encode(py, &decode::<Read>(kind, value).map_err(py_err)?)),
        "relay_params" => {
            let params: RelayParams = decode(kind, value).map_err(py_err)?;
            params.chunks.check().map_err(py_err)?;
            params.chunks.check_have(&params.have).map_err(py_err)?;
            Ok(encode(py, &params))
        }
        "relay_info" => Ok(encode(
            py,
            &decode::<RelayInfo>(kind, value).map_err(py_err)?,
        )),
        "layout" => Ok(encode(py, &layout_of(value).map_err(py_err)?)),
        _ => Err(py_err(Error::Invalid(format!("no value of kind {kind:?}")))),
    }
}

#[pyfunction]
fn dist_chunks_even<'py>(
    py: Python<'py>,
    total: u64,
    chunk_bytes: u64,
    content: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let chunks = Chunks::even(total, chunk_bytes, content).map_err(py_err)?;
    Ok(encode(py, &chunks))
}

/// A tree of `shape` (`chain`, `star` or `fan_out`, which takes `k`) over `n` peers.
#[pyfunction]
fn dist_tree<'py>(
    py: Python<'py>,
    shape: &str,
    n: usize,
    k: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let tree = match shape {
        "chain" => Tree::chain(n),
        "star" => Tree::star(n),
        "fan_out" => Tree::fan_out(n, k).map_err(py_err)?,
        _ => return Err(py_err(Error::Invalid(format!("no tree shape {shape:?}")))),
    };
    Ok(encode(py, &tree))
}

/// The tree over `peers`, a JSON array of peers.
#[pyfunction]
fn dist_host_first<'py>(py: Python<'py>, peers: &[u8], k: usize) -> PyResult<Bound<'py, PyBytes>> {
    let peers: Vec<PeerSpec> = decode("list of peers", peers).map_err(py_err)?;
    Ok(encode(py, &Tree::host_first(&peers, k).map_err(py_err)?))
}

/// The grouped tree over `peers`, a JSON array of peers.
#[pyfunction]
fn dist_grouped<'py>(py: Python<'py>, peers: &[u8], k: usize) -> PyResult<Bound<'py, PyBytes>> {
    let peers: Vec<PeerSpec> = decode("list of peers", peers).map_err(py_err)?;
    Ok(encode(py, &Tree::grouped(&peers, k).map_err(py_err)?))
}

#[pyfunction]
fn dist_layout_reads<'py>(py: Python<'py>, layout: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    Ok(encode(py, &layout_of(layout).map_err(py_err)?.reads()))
}

/// `{"layout": ..., "reads": ...}`: the layout with `peer` added and `starved` re-attached, and
/// the reads that are new.
#[pyfunction]
fn dist_layout_add_peer<'py>(
    py: Python<'py>,
    layout: &[u8],
    peer: &[u8],
    starved: Vec<usize>,
) -> PyResult<Bound<'py, PyBytes>> {
    let mut layout = layout_of(layout).map_err(py_err)?;
    let peer = decode("peer", peer).map_err(py_err)?;
    let reads = layout.add_peer(peer, &starved).map_err(py_err)?;
    Ok(encode(
        py,
        &serde_json::json!({"layout": layout, "reads": reads}),
    ))
}

/// `{"layout": ..., "starved": ...}`: the layout without peer `id`, and the peers left without
/// a source.
#[pyfunction]
fn dist_layout_remove<'py>(
    py: Python<'py>,
    layout: &[u8],
    id: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let mut layout = layout_of(layout).map_err(py_err)?;
    let starved = layout.remove(id).map_err(py_err)?;
    Ok(encode(
        py,
        &serde_json::json!({"layout": layout, "starved": starved}),
    ))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dist_validate, m)?)?;
    m.add_function(wrap_pyfunction!(dist_chunks_even, m)?)?;
    m.add_function(wrap_pyfunction!(dist_tree, m)?)?;
    m.add_function(wrap_pyfunction!(dist_host_first, m)?)?;
    m.add_function(wrap_pyfunction!(dist_grouped, m)?)?;
    m.add_function(wrap_pyfunction!(dist_layout_reads, m)?)?;
    m.add_function(wrap_pyfunction!(dist_layout_add_peer, m)?)?;
    m.add_function(wrap_pyfunction!(dist_layout_remove, m)?)?;
    m.add_class::<super::broadcast::python::PyBroadcast>()?;
    Ok(())
}
