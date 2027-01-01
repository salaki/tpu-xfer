//! The relay of `tpu_xfer.dist` for Python: a [`Relay`] and its watch, taking and giving JSON
//! bytes for the values the caller's channel carries, and waiting with the GIL released.

use std::sync::Mutex;

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde::Serialize;

use super::{py_err, runtime, secs, PyAgent, PyDescList, PyGrant, PyPeer};
use crate::dist::relay::{Relay, RelayParams, RelayWatch};
use crate::{Error, Region, Sum};

fn encode<'py, T: Serialize>(py: Python<'py>, value: &T) -> Bound<'py, PyBytes> {
    PyBytes::new(py, &serde_json::to_vec(value).expect("a value encodes"))
}

/// One peer's side of a broadcast.
#[pyclass(module = "tpu_xfer._native", name = "Relay", frozen)]
struct PyRelay {
    relay: Relay,
    /// The regions of the relay's destination, kept registered while the relay runs.
    _regions: Vec<Region>,
}

#[pymethods]
impl PyRelay {
    fn add_source(&self, source: &str, peer: &PyPeer, grant: &PyGrant) -> PyResult<()> {
        let (peer, grant) = (peer.0.clone(), grant.0.clone());
        self.relay.add_source(source, peer, grant).map_err(py_err)
    }

    fn drop_source(&self, source: &str, why: &str) -> PyResult<()> {
        self.relay.drop_source(source, why).map_err(py_err)
    }

    fn open_edge(&self, child: &str) -> PyResult<PyGrant> {
        Ok(PyGrant(self.relay.open_edge(child).map_err(py_err)?))
    }

    fn close_edge(&self, child: &str) {
        self.relay.close_edge(child);
    }

    /// Chunk `chunk` has landed, with `crc32c`, its CRC-32C, if the caller has taken it.
    #[pyo3(signature = (chunk, crc32c = None))]
    fn land(&self, py: Python<'_>, chunk: usize, crc32c: Option<u32>) -> PyResult<()> {
        let sum = crc32c.map(Sum::Crc32c);
        py.detach(|| self.relay.land(chunk, sum)).map_err(py_err)
    }

    fn commit(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.relay.commit()).map_err(py_err)
    }

    fn fail(&self, why: &str) {
        self.relay.fail(why);
    }

    fn watch(&self) -> PyRelayWatch {
        PyRelayWatch(Mutex::new(self.relay.watch()))
    }

    /// The report as JSON, once every chunk is held and checked, waiting at most `timeout_s` if
    /// given (TimeoutError past it); raises the error that ended the relay.
    #[pyo3(signature = (timeout_s = None))]
    fn wait<'py>(&self, py: Python<'py>, timeout_s: Option<f64>) -> PyResult<Bound<'py, PyBytes>> {
        let got = py.detach(|| {
            runtime().block_on(async {
                match timeout_s {
                    Some(t) => tokio::time::timeout(secs(t), self.relay.done()).await.ok(),
                    None => Some(self.relay.done().await),
                }
            })
        });
        match got {
            Some(report) => Ok(encode(py, &report.map_err(py_err)?)),
            None => Err(pyo3::exceptions::PyTimeoutError::new_err(format!(
                "the relay did not complete within {timeout_s:?} s"
            ))),
        }
    }

    fn close(&self, py: Python<'_>) {
        py.detach(|| runtime().block_on(self.relay.close()));
    }
}

/// A relay's events as they happen.
#[pyclass(module = "tpu_xfer._native", name = "RelayWatch", frozen)]
struct PyRelayWatch(Mutex<RelayWatch>);

#[pymethods]
impl PyRelayWatch {
    /// The events since the last call, as a JSON list.
    fn events<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let events = self.0.lock().unwrap().events();
        encode(py, &events)
    }

    /// Waits for events not yet read, at most `timeout_s` if given: true; false on the timeout,
    /// or once the relay is closed and every event has been read.
    #[pyo3(signature = (timeout_s = None))]
    fn changed(&self, py: Python<'_>, timeout_s: Option<f64>) -> bool {
        py.detach(|| {
            let mut watch = self.0.lock().unwrap();
            runtime().block_on(async {
                match timeout_s {
                    Some(t) => tokio::time::timeout(secs(t), watch.changed())
                        .await
                        .unwrap_or(false),
                    None => watch.changed().await,
                }
            })
        })
    }
}

/// A relay of `params`, JSON of [`RelayParams`], into `dest`.
#[pyfunction]
fn dist_relay(agent: &PyAgent, params: &[u8], dest: &PyDescList) -> PyResult<PyRelay> {
    let params: RelayParams = serde_json::from_slice(params)
        .map_err(|e| py_err(Error::Invalid(format!("relay params: {e}"))))?;
    let relay = agent.0.relay(params, dest.list.clone()).map_err(py_err)?;
    Ok(PyRelay {
        relay,
        _regions: dest.regions.clone(),
    })
}

/// The agent's relays whose id starts with `prefix`, as a JSON list.
#[pyfunction]
fn dist_relays<'py>(py: Python<'py>, agent: &PyAgent, prefix: &str) -> Bound<'py, PyBytes> {
    encode(py, &agent.0.relays(prefix))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRelay>()?;
    m.add_class::<PyRelayWatch>()?;
    m.add_function(wrap_pyfunction!(dist_relay, m)?)?;
    m.add_function(wrap_pyfunction!(dist_relays, m)?)?;
    Ok(())
}
