# ViT 工业表面缺陷检测

面向固定工位的离线检测工程。Qt 测试端或控制台动态加载 VitAlgo，DLL 通过本机标准输入输出启动 Python 检测进程。同一批图片共用一次模型加载，无需 HTTP 服务。也可以独立使用 Python。

## 运行

在项目根目录打开 PowerShell。Python 3.10 以上，按本机 GPU 环境安装 PyTorch，再安装其余依赖。已验证的本地环境使用 PyTorch 2.7.1 + CUDA 11.8。

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python -m engine.detect "data/sample.png"
    python -m engine.detect --view 1_0 "data/a.png" "data/b.png"

仓库只提供源码和配置。实际检测还需要以下本地文件，复制到 assets 下即可。没有本地资源时可运行纯图像处理测试。

| 文件 | 用途 |
|---|---|
| dinov2_vits14_reg4_pretrain.pth | DINOv2 ViT-S/14 with registers 预训练参数 |
| contrast.pt | 最后四层 QKV 的 LoRA 权重，rank 8，alpha 16 |
| 1_0.npz、1_1.npz 等 | 每个视角各一套模板，含灰度中值图 med、平滑图 t 和掩码 m |

自动模式只选择当前产品的两个姿态。其他视角请显式指定。参数见 config/detector.json。更换权重或模板后需要重新标定，重启进程生效。

## 检测逻辑

1. ECC 平移配准，模板绝对差分。主通道按阈值 100、面积至少 200 筛选，最多 8 框。
2. 补充通道在模板亮度均匀处用两档阈值找弱缺陷，去重后最多补充 4 框。
3. 对模板和待检图的同位置区域裁剪、缩放至 224×224，取对应 Patch Token 余弦距离最大值。任一候选分数超过该视角阈值则报警。无候选时跳过推理。不使用良品向量库。

每图一行 JSON。boxes 按配准坐标系输出 [x,y,宽,高,连通域面积]，与 scores 一一对应。分数不是概率。SUSPECT 为疑似异常，NO_ALARM 表示本次未触发报警。VIEW_REVIEW、SIZE_REVIEW、ALIGN_REVIEW 和 ERROR 均需复核。此版本不包含生产失焦放行、相机采集或 PLC 控制。合成缺陷测试不能代替产线验证。

## C++ 和 Qt

Windows x64、Visual Studio 2022、CMake、Qt 5.14 及以上的 Qt 5 套件。将 QTDIR 指向 Qt 的 MSVC x64 目录。

    $env:Path = "$env:QTDIR/bin;$env:Path"
    $env:VIT_PYTHON = (Get-Command python).Source
    cmake -S . -B build -G "Visual Studio 17 2022" -A x64 "-DCMAKE_PREFIX_PATH=$env:QTDIR"
    cmake --build build --config Release
    ./build/Release/vit_cli.exe "data/sample.png"
    ./build/Release/vit_gui.exe

cpp/ibasealgorithm.h 定义离线接口。客户端按应用所在目录查找 VitAlgo.dll，通过 CreateExportAlgObj / DeleteExportAlgObj 管理对象生命周期。Qt 窗口在后台线程批量执行，输出文本结果。首张耗时包含 Python 和模型启动。超时或子进程异常时返回 ERROR。

保留 WIKKY MIT 工程的抽象接口、工厂导出和离线测试思路。新版接口传文件路径和 JSON，无法直接替换旧 SingleMat ABI。OpenCV 图像处理运行在 Python 内，C++ 构建无需 OpenCV SDK。原项目许可见 LICENSE。第三方模型和依赖按各自许可使用。

## 可选训练与标定

将良品按视角分别放入 data/template、data/train 和 data/cal 下的子目录。训练、标定和测试使用独立工件。模板使用同姿态、同尺寸、位置接近的奇数张图片，至少三张。新建模板不会覆盖既有文件。核对前景掩码，尤其是高反光和背景较亮的工位。

    python -m engine.setup_view template 1_0 data/template/1_0
    python -m engine.train data/train
    python -m engine.setup_view calibrate 1_0 data/cal/1_0

训练脚本针对 5120×3840 图片，从良品合成划痕、斑点、裂纹和凹坑，使用局部三元组损失训练，默认写入 assets/candidate.pt。它不会自动替换正在使用的模型。验证并备份原权重后，将要标定的权重放到 assets/contrast.pt，再执行 calibrate。按原实验规则从正常对照区域计算第 90 百分位，将打印出的阈值写入配置的 limits 对应项。新视角需要先在 limits 注册 ID。保留独立测试集评估误报、漏检和延迟。
