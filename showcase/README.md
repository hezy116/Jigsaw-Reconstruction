# 项目展示页

用于快速向他人展示项目：内容 → 直观体验 → 方法。

## 文件与打开方式

| 文件 | 用途 |
|---|---|
| `自动拼图重建.pdf` | **3 页 PDF**，适合直接发给别人、任何设备都能打开；不含交互滑块，改为并排展示输入/输出 |
| `showcase_standalone.html` | **单文件 HTML**，图片已内嵌（约 2.6MB），可交互拖动滑块；直接发给别人双击浏览器打开即可 |
| `index.html` + `assets/` | 本地展示页（需要同目录 `assets/`，不要单独发 `index.html`） |
| `showcase_print.html` | 转 PDF 用的打印版 HTML 源文件 |

> 说明：`showcase_standalone.html` 只依赖 Google Fonts（在线字体）；断网时会自动回退到系统字体，不影响打开和内容。  
> 如果对方的邮件/微信会拦截 HTML 附件，优先发 `自动拼图重建.pdf`。

## 页面内容

1. **Top**：一句话说明 + 4 个关键数字（65→69 exact、24/24 外部、99.1% pair top-1、3 种尺寸）。
2. **Input → Output**：交互滑块对比「打乱碎片 ↔ 重建结果」（PDF 中为并排图）。
3. **Output**：4×5 / 6×8 / 8×10 三张重建结果（Cleveland CC0 扩充集）。
4. **Where it breaks**：MGC 失败样例（437189_6x8）：红/绿邻接边诊断 + learned 修复。
5. **Method**：先用“打分 → 装配”两步和三个评测词建立直觉，再讲四步进化（L1 → MGC → pointer/portfolio → learned HGB），附 LP/MILP 旁支。
6. **Footer**：数据来源/许可、OOF 边界、文件位置。

## 重新生成

```bash
cd ../code
python experiments/make_showcase.py
```

```bash
# 重新生成单文件 HTML（在 showcase/ 下执行）
python - <<'PY'
import base64, re
from pathlib import Path
html=Path('index.html').read_text(encoding='utf-8')
def repl(m):
    rel=m.group(1)
    b64=base64.b64encode(Path(rel).read_bytes()).decode('ascii')
    return f'src="data:image/jpeg;base64,{b64}"'
html_emb=re.sub(r'src="(assets/[^"]+)"', repl, html)
idx=html_emb.find('</style>')
head,body=html_emb[:idx+7],html_emb[idx+7:]
Path('showcase_standalone.html').write_text(f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
{head}</head><body>{body}</body></html>''',encoding='utf-8')
PY
```

PDF 用 Edge headless 由 `showcase_print.html` 生成：

```bash
msedge --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="自动拼图重建.pdf" --virtual-time-budget=5000 \
  "file:///C:/Users/T14/Desktop/CS182/Project/jigsaw-project/showcase/showcase_print.html"
```
