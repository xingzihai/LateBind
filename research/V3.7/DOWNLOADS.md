# V3.7 权重和训练断点

[独立 Release](https://github.com/xingzihai/LateBind/releases/tag/coder-v3.7-research) · [ZIP 与各成员 SHA-256](assets_manifest.json) · [远端核对](remote_assets.json) · [验证与恢复](REPRODUCE.md)

共 12 个 ZIP，按作业完整保存 54 个模型。每包包含各臂终点、每 20M 的共同快照及含优化器的 pair.pt。模型结构依赖本目录和同级 V3.6 的实际归档源码。快照不能用来无损续训。各包独立，可按需下载。未包含原始受限训练集、凭据或主机连接。

|前缀|三种子各一包|预算及臂|
|---|---|---|
|P1|M 组|100M × 标准、Taux、shuffle、base、S|
|F1|F 组|100M × 同上，设置位于 supplement/P1-种子|
|O|原 M|40M × TO、LO|
|mix|混合题对|40M × TD、TV、TN、LD、LV、LN|

- [V37-F1-3711.zip](https://github.com/xingzihai/LateBind/releases/download/coder-v3.7-research/V37-F1-3711.zip)　1,285,516,790 字节
- [V37-F1-3712.zip](https://github.com/xingzihai/LateBind/releases/download/coder-v3.7-research/V37-F1-3712.zip)　1,285,516,790 字节
- [V37-F1-3713.zip](https://github.com/xingzihai/LateBind/releases/download/coder-v3.7-research/V37-F1-3713.zip)　1,285,516,790 字节
- [V37-O-3711.zip](https://github.com/xingzihai/LateBind/releases/download/coder-v3.7-research/V37-O-3711.zip)　342,801,755 字节
- [V37-O-3712.zip](https://github.com/xingzihai/LateBind/releases/download/coder-v3.7-research/V37-O-3712.zip)　342,801,755 字节
- [V37-O-3713.zip](https://github.com/xingzihai/LateBind/releases/download/coder-v3.7-research/V37-O-3713.zip)　342,801,755 字节
- [V37-P1-3711.zip](https://github.com/xingzihai/LateBind/releases/download/coder-v3.7-research/V37-P1-3711.zip)　1,285,516,790 字节
- [V37-P1-3712.zip](https://github.com/xingzihai/LateBind/releases/download/coder-v3.7-research/V37-P1-3712.zip)　1,285,516,790 字节
- [V37-P1-3713.zip](https://github.com/xingzihai/LateBind/releases/download/coder-v3.7-research/V37-P1-3713.zip)　1,285,516,790 字节
- [V37-mix-3711.zip](https://github.com/xingzihai/LateBind/releases/download/coder-v3.7-research/V37-mix-3711.zip)　1,028,398,493 字节
- [V37-mix-3712.zip](https://github.com/xingzihai/LateBind/releases/download/coder-v3.7-research/V37-mix-3712.zip)　1,028,398,493 字节
- [V37-mix-3713.zip](https://github.com/xingzihai/LateBind/releases/download/coder-v3.7-research/V37-mix-3713.zip)　1,028,398,493 字节
