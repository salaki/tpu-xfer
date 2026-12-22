//! The README's Rust quick start is `examples/quick_start.rs`, character for character, and runs.

mod quick_start {
    include!("../examples/quick_start.rs");

    #[test]
    fn the_readmes_rust_quick_start_is_the_example_and_runs() {
        let readme = include_str!("../README.md");
        let example = include_str!("../examples/quick_start.rs");
        assert!(
            readme.contains(&format!("\n```rust\n{example}```\n")),
            "README.md's Rust quick start is not examples/quick_start.rs"
        );
        main().unwrap();
    }
}
