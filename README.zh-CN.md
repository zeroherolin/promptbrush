# promptbrush

[English](README.md) | **简体中文**

以提示词为笔：调用 OpenAI 兼容 `/v1/images` 接口的单文件命令行工具与 Python 库。支持根据提示词生成图片，或基于一张、多张参考图编辑。

想在浏览器里圈选局部、把每次修改留在版本树上，可以用基于本项目的 [brushgraft](https://github.com/zeroherolin/brushgraft)。

```bash
promptbrush '一只戴着宇航员头盔的柯基犬，皮克斯风格'
promptbrush -i cat.png -i hat.png '让这只猫戴上这顶帽子'
```

## 特性

- 用 `-i` 传入图片或目录即为编辑，否则为生成。
- `-n N` 拆成 N 个单张请求，最多 4 个并发，单张失败不影响其余。
- 按指数退避重试，并按 `Retry-After` 等待（最多一分钟）。服务端尚未处理就拒绝的请求（连接失败、429、502、503、Cloudflare 520–523）最多重试四次；可能已生成并计费的请求（超时、500、504、524）只重发一次。证书或代理错误、525/526 和额度用尽不重试。
- 尺寸、参考图和保存目录在本地先检查，有误时不发出付费请求。
- 日志写入 stderr，stdout 每行一个已保存的文件路径。
- `create_image` 返回图片字节，可在 Python 中调用，见[作为 Python 库使用](#作为-python-库使用)。
- 单文件，只依赖 `requests`，Python 3.10+。

## 安装

```bash
git clone https://github.com/zeroherolin/promptbrush.git
cd promptbrush
pip install -e .          # 或：pip install git+https://github.com/zeroherolin/promptbrush.git
cp config.example .env    # 然后填入 API Key
```

| 变量 | 说明 |
| --- | --- |
| `PROMPTBRUSH_API_KEY` | 必填 |
| `PROMPTBRUSH_BASE_URL` | 服务地址，填到 `/v1` 为止；默认 `https://api.openai.com/v1` |

环境变量优先于 `.env`；`.env` 从 `promptbrush.py` 所在目录读取，装到 site-packages 时请改用环境变量。

## 使用

```text
promptbrush [prompt ...] [-i PATH] [-s SIZE] [-n NUM] [-m MODEL] [-o DIR]
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `prompt` | | 提示词；省略时读取脚本目录下的 `prompt.md` |
| `-i, --image` | | 参考图片或目录，可重复；指定后进入编辑模式 |
| `-s, --size` | `1600x1200` | `宽x高` 或 `auto` |
| `-n, --num` | `1` | 生成数量，1 到 10 |
| `-m, --model` | `gpt-image-2.5-flare` | 模型名称 |
| `-o, --output` | `.` | 保存目录 |

```bash
promptbrush -s 3840x2160 -n 2 -o out/ '清晨的江南水乡，石桥倒影，薄雾'
promptbrush -i ./refs/ '参考这些图片的风格，画一座灯塔'
promptbrush '一只猫' > saved.txt    # stdout 每行一个已保存的路径
```

退出码：至少保存了一张为 `0`；一张也没保存，或尺寸、路径等取值无效为 `1`；参数格式错误为 `2`；Ctrl+C 中断为 `130`。设置 `NO_COLOR` 可关闭日志配色。

## 模型

2026 年 12 月在一个 OpenAI 兼容中转服务上的实测结果；可用模型取决于你的服务商。

| 模型 | 单张耗时 | 输出尺寸 | 编辑时与原图对齐 | 备注 |
| --- | --- | --- | --- | --- |
| `gpt-image-2` | 15–40s | 精确，16×16–8192×8192 | 是 | 审核最宽松 |
| `gpt-image-2.5` | 15–30s | 精确，16×16–8192×8192 | 是 | |
| `gpt-image-2.5-flare` | 15–30s | 精确，16×16–8192×8192 | 是 | **默认** |
| `gpt-image-2.5-sunburst` | 20–50s | 精确，16×16–8192×8192 | 是 | 画质最佳 |
| `gpt-image-2.6` | 15–40s | 精确，16×16–8192×8192 | 是 | |
| `gpt-image-2.6-flare` | 15–30s | 精确，16×16–8192×8192 | 是 | |
| `gpt-image-2.6-sunburst` | 15–35s | 精确，16×16–8192×8192 | 是 | |
| `gemini-3-pro-image` | 15–35s | 宽高比（10 种）+ 1K/2K/4K | 是 | 即 Nano Banana Pro |
| `gemini-3-pro-image-preview` | 15–35s | 宽高比 + 1K/2K/4K | 是 | |
| `gemini-3.1-flash-image` | 15–30s | 宽高比 + 1K/2K/4K | 是 | 最快 |
| `gemini-3.1-flash-image-preview` | 15–30s | 宽高比 + 1K/2K/4K | 是 | |
| `gemini-nano-banana-2.1` | 20–45s | 宽高比 + 1K/2K/4K | 是 | |
| `gemini-nano-banana-3` | 15–35s | 宽高比 + 1K/2K/4K | 是 | |

“对齐”指编辑结果保持原图取景，可以逐像素对照或贴回原图。

**尺寸。** `gpt-image-2*` 会按 `-s` 精确出图：实测 16×16 到 8192×8192、以及 16384×1024（16:1）都能出图，不要求是 16 的倍数（1000×1000、800×800 均可）。超出该实测范围时 promptbrush 只给出警告，不会拒绝发送；`fit_size` 会把编辑尺寸限制在范围内。

**Gemini 尺寸。** Gemini 系列忽略 `-s`，改用 `aspect_ratio` 和 `image_size`；`size_request` 会把 `-s` 映射成这两个参数。宽高比：1:1、2:3、3:2、3:4、4:3、4:5、5:4、9:16、16:9、21:9（最宽）。`image_size` 按像素数选择：150 万以内为 1K，800 万以内为 2K，再大为 4K。实测 2K 3:2 输出为 2528×1696（个别 `gemini-3.1-flash-image` 调用返回 1264×848）。比例与原图一致时，它们的编辑结果也保持原图取景。

**其他。** 上表中没有模型遵守 `mask`。带 10 张输入图时（要修改的图、标注图和 8 张参考图，提示词里逐张说明位置），`gpt-image-2*` 和 Gemini 系列都用对了提示词指定的参考图；若某个模型的 `ModelInfo.images` 小于要发送的图片数，promptbrush 仍会拒绝（`check_images`）。在本中转服务上，`gpt-image-1`、`gpt-image-1.5`、`gemini-2.5-flash-image`、`gemini-2.5-flash-image-hd`、`gemini-2.5-flash-image-preview` 和 `gemini-3.1-flash-lite-image` 多次重试仍返回 403、402 或 500，因此未列入。这张表也以 `promptbrush.MODELS` 提供，并列在 `--help` 末尾。

## 作为 Python 库使用

```python
import promptbrush as pb

gen = pb.create_image("一只戴着宇航员头盔的柯基犬", size="1536x1024")

photo = open("cat.png", "rb").read()
gen = pb.create_image("给猫戴上一顶红色毛线帽", images=[photo],
                      size=pb.fit_size(1600, 1200))  # 与原图同比例
open("out.png", "wb").write(gen.images[0])
```

每次调用发送一个请求，重试已内置。输入无效时在发送前抛 `ValueError`；接口失败（包括响应里没有图片）抛 `pb.ImageAPIError`，带 `.status`、`.code` 与 `.moderated`；用 `with pb.log_sink(callback):` 可以接管日志。

## 注意事项

- 超时或网关 524 后重发的请求可能计费两次：服务端可能已经完成了第一次。
- 响应中的图片链接只通过 http(s) 下载，最大 64 MB。
- 内容审核拦截时，实测的中转服务返回 HTTP 451，OpenAI 返回 `400 moderation_blocked`；不同模型的通过率差别很大。

## 开发

```bash
python -m unittest -v test_promptbrush    # 全部离线，约 1 秒
```

## 许可证

MIT — 见 [LICENSE](LICENSE)。
