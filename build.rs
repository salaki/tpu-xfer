//! Compiles the protos of `proto/` (TensorStore's key-value store service) with protox, a protobuf
//! compiler in Rust, so that the `grpc` feature's build needs no `protoc`.

#[cfg(feature = "grpc")]
fn main() {
    let proto = "proto/tensorstore/kvstore/tsgrpc/kvstore.proto";
    println!("cargo:rerun-if-changed=proto");
    let fds = protox::compile([proto], ["proto"]).expect("the vendored protos compile");
    tonic_prost_build::configure()
        // A value arrives as slices of the received buffer, not copied out of it.
        .bytes(".")
        .compile_fds(fds)
        .expect("the key-value store service generates");
}

#[cfg(not(feature = "grpc"))]
fn main() {}
