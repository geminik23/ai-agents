fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if cfg!(feature = "mcp-integration")
        && matches!(
            (
                std::env::var("CARGO_CFG_TARGET_OS").as_deref(),
                std::env::var("CARGO_CFG_TARGET_ARCH").as_deref(),
                std::env::var("CARGO_CFG_TARGET_ENV").as_deref(),
            ),
            (Ok("windows"), Ok("x86_64"), Ok("msvc"))
        )
    {
        // The current-thread harness polls the eval, agent and MCP client on the main stack.
        // Native debug overflowed at 1 MiB and passed at 1088 KiB. Reserve headroom only for this host.
        const STACK_RESERVE_BYTES: u32 = 2 * 1024 * 1024;
        println!("cargo:rustc-link-arg-bin=xtask=/STACK:{STACK_RESERVE_BYTES}");
    }
}
