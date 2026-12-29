# 工业冲压件表面缺陷检测

面向固定工位的 Windows 离线检测工具。OpenCV 定位候选区域，DINOv2 比较待检图与正常模板的局部特征。Qt 窗口与命令行共用 C++ DLL，直接调用 ONNX Runtime。**部署端无需 Python、PyTorch 或网络服务。**

| 使用场景 | 入口 |
|---|---|
| 已有部署包，批量检测图像 | [运行部署包](#运行部署包) |
| 从源码编译 DLL 和测试端 | [构建与打包](#构建与打包) |
| 更换产品、模板或模型 | [训练与导出](#训练与导出) |
| 查看调参、微调、泛化与部署结果 | [实验报告与数据表](benchmarks/README.md) |

## 检测结果

在 RTX 2060 上，C++ 部署将 198 张 PNG 的平均单张耗时从 **705.08 ms 降至 483.10 ms**，其中 196 张与旧版判定一致。新版误报 1/18 张良品，已知类型合成缺陷漏检 0/72，未参与训练的类型漏检 13/108。样本复用了 18 张良品底图，实际产线表现仍待验证。

[查看实验条件和分类型结果](benchmarks/README.md) · [查看汇总 CSV](benchmarks/summary.csv)

## 运行部署包

保留整个 `deploy/` 目录，双击 `vit_gui.exe` 选择图片，或在项目根目录使用 PowerShell。运行环境为 Windows x64、VC++ 2015–2022 x64 运行库和系统 DirectML。验证环境为 Windows 11、系统 DirectML 1.15.6、RTX 2060。

    ./deploy/vit_cli.exe "data/a.png" "data/b.png"
    ./deploy/vit_cli.exe --view 2_0 "data/c.png"
    $env:VIT_BACKEND = "cpu"
    ./deploy/vit_cli.exe --view 1_0 "data/a.png"
    $env:VIT_BACKEND = "dml"

- 默认使用 DirectML，优先选择专用显存最大的硬件适配器。显式设置 cpu 可切换到 CPU 推理。
- 自动选择范围由 [配置文件](config/detector.json) 的 auto_views 指定，默认仅 1_0、1_1。其他工位需指定 --view。
- 每张图输出一行 JSON。boxes 是配准坐标系下的 [x, y, 宽, 高, 连通域面积]，与 scores 一一对应。数值为余弦距离，越高越异常。ms 包含读图和检测，不含会话初始化。
- SUSPECT 表示至少一处超过阈值。NO_ALARM 表示未触发报警。VIEW_REVIEW、SIZE_REVIEW、ALIGN_REVIEW 和 ERROR 需要复核。命令行返回码 0 只表示调用完成，业务判定应读取 decision。

本工程不包含相机采集、PLC、生产失焦放行或自动剔除。合成缺陷回归结果不能代替现场验收。

## 代码结构

| 模块 | 职责 |
|---|---|
| [cpp/vision.h](cpp/vision.h) | 模板读取、ECC 平移配准、两路候选筛选、裁剪和归一化 |
| [cpp/encoder.h](cpp/encoder.h) | DirectML / CPU 会话、输入输出校验、Patch 特征评分 |
| [cpp/plugin.cpp](cpp/plugin.cpp) | 装载配置、选择视角、执行检测、返回 JSON |
| [cpp/client.h](cpp/client.h) | 动态加载 VitAlgo.dll，管理算法对象生命周期 |
| [cpp/gui.cpp](cpp/gui.cpp) 与 [cpp/cli.cpp](cpp/cli.cpp) | Qt 批量测试和命令行入口 |
| [engine](engine) | 开发机训练、标定、PyTorch 参考实现和 ONNX 导出 |

DLL 通过 CreateExportAlgObj 和 DeleteExportAlgObj 管理 [IBaseAlg](cpp/ibasealgorithm.h)。每个实例复用一个会话和输入缓冲区，应串行调用。接口传递文件路径、视角和 JSON，不能直接替换旧 SingleMat 接口。

主通道对平滑后的模板差分做阈值分割，默认差分阈值 100、最小连通域面积 200，保留至多 8 框。补充通道在亮度均匀处以 100 和 50 两档阈值补检，去重后最多增加 4 框。没有候选时跳过模型推理。

每个候选从模板和配准图裁出同位置区域。输入 images 为 float32 [2,3,224,224]，输出 patches 为 [2,256,384]。逐位置计算归一化特征的余弦距离，取最大值与该视角的 limits 比较。

## 构建与打包

源码仓库不分发模型、产品模板、原图、第三方 SDK 或二进制部署包。仅编译不需要模型，运行和打包需要本地推理资源。

1. 准备 VS 2022、Windows SDK、CMake、Qt 5.14 MSVC x64 和 OpenCV 4.5.1 world。将 QTDIR 指向 Qt 套件目录，OpenCV_DIR 指向包含 OpenCVConfig.cmake 的目录。
2. 解压 [Microsoft.ML.OnnxRuntime.DirectML 1.22.0](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime.DirectML/1.22.0) 至 ort，保留 build/native/include 与 runtimes/win-x64/native。自定义位置时给 CMake 传入 -DORT_ROOT，给打包脚本传同一路径的 -OrtRoot。
3. 准备 assets/dino.onnx 及每个配置视角对应的三张 PNG。例如 1_0_med.png、1_0_t.png、1_0_m.png 分别是中值模板、平滑模板和掩码。也可以从开发机导出。
4. 在项目根目录执行以下命令。

    cmake -S . -B build -G "Visual Studio 17 2022" -A x64 "-DCMAKE_PREFIX_PATH=$env:QTDIR" "-DOpenCV_DIR=$env:OpenCV_DIR"
    cmake --build build --config Release
    ./package.ps1 -QtDir $env:QTDIR

打包脚本检查配置所需文件并复制 Qt、OpenCV、ONNX Runtime 和推理资源。建议分发前用 -Output 指定空目录，避免旧资产残留。部署包使用自己的 config/detector.json，修改源码目录的配置后需重新打包。产品模板仅在授权范围内使用。

## 训练与导出

以下命令仅供开发机使用，验证环境为 Python 3.11、PyTorch 2.7.1。先按 GPU 选择 PyTorch 构建，再安装其他依赖。

    python -m pip install -r requirements.txt
    python -m pip install onnx==1.17.0
    python -m unittest discover -s tests -v

已有参数时，将 dinov2_vits14_reg4_pretrain.pth、contrast.pt 和各视角的 .npz 模板放入 assets。执行以下命令合并最后四层 QKV 的 LoRA 权重，导出 opset 17 模型及无损模板 PNG。导出脚本检查合并前后的特征误差和 ONNX 结构。

    python -m engine.export_onnx

从头训练时，将正常图按视角分别放在 data/template、data/train、data/cal 下。每个模板使用至少三张同姿态、同尺寸、位置接近的良品，数量为奇数。分开训练、标定、测试工件。新建模板不会覆盖已有文件。

    python -m engine.setup_view template 1_0 data/template/1_0
    python -m engine.train data/train

训练程序针对 5120×3840 图片生成划痕、斑点、凹坑和裂纹三元组，默认写入 assets/candidate.pt。备份旧模型，将待评估参数复制为 assets/contrast.pt，再对每个视角执行标定。新视角先在 limits 注册 ID。

    python -m engine.setup_view calibrate 1_0 data/cal/1_0

将打印的正常对照分数第 90 百分位写入对应 limits。更换模型或模板后重新标定、导出、打包并在独立测试集上验证。原框架的许可信息见 [LICENSE](LICENSE)。
