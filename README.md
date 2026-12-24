# rigmesh-vgpu

Virtual Pooled GPU coordinator, live frame-boundary backend switching, native C11 Vulkan ICD proxy, and anti-cheat remote-stream fallback planner for **rigmesh**.

## Honest Boundaries

- Applications targeting Vulkan (or DXVK/Zink without anti-cheat) see a single virtual GPU (`Rigmesh Virtual Pooled GPU`) backed by host-mirrored shadow resources, allowing live hot-switching between local, LAN, and Android GPUs at frame boundaries without restarting the application.
- Games protected by kernel/user-space anti-cheat (such as Easy Anti-Cheat in Brawlhalla PC) block unsigned user-space Vulkan/DirectX hooks. `RemoteStreamFallbackPlanner` detects and refuses direct injection for anti-cheat targets, emitting a low-latency remote-render + hardware-encoded stream specification instead.

## License

MIT — see [LICENSE](LICENSE).
