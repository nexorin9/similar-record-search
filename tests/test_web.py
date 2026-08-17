"""Task 27 · 医生工作站内嵌页面 · Web 静态资源 + 表单契约测试。

覆盖：
- 静态资源路由 /web/index.html → 200 + 含表单 / 警示横幅 / 导出按钮
- /web/style.css → 200 + 含基础样式
- /web/app.js → 200 + 含 fetch POST /search
- README / 源码 / 模板中**不出现**灵感库上游项目名（grep 断言）
- iframe 上层 div 默认 900px max-width（响应式）

说明：
- 静态资源由 FastAPI StaticFiles 在 ``create_app`` 里以 ``/web`` 挂载
  （app.py ``app.mount("/web", StaticFiles(directory="src/web", html=True), name="web")``）
- 测试用 httpx + ASGITransport 直接驱动 ASGI app，**不需启动 uvicorn**
- 不修改任何业务返回内容
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# 路径 / 依赖准备
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "src" / "web"
INDEX_HTML = WEB_DIR / "index.html"
STYLE_CSS = WEB_DIR / "style.css"
APP_JS = WEB_DIR / "app.js"


# ---------------------------------------------------------------------------
# 文件存在性 + 基础结构（不上 ASGI，磁盘级别即可）
# ---------------------------------------------------------------------------


class TestWebStaticFiles:
    """确认拆分后的 3 个文件均落盘、可读。"""

    def test_index_html_exists(self):
        assert INDEX_HTML.is_file(), f"缺少 {INDEX_HTML}"

    def test_style_css_exists(self):
        assert STYLE_CSS.is_file(), f"缺少 {STYLE_CSS}"

    def test_app_js_exists(self):
        assert APP_JS.is_file(), f"缺少 {APP_JS}"

    def test_index_html_uses_split_assets(self):
        """HTML 必须 link style.css 与 script app.js，不再内嵌全部样式/脚本。"""
        html = INDEX_HTML.read_text(encoding="utf-8")
        # 拆分标志：HTML 引入外部资源而非内嵌 <style>/<script>
        assert "style.css" in html, "index.html 必须 link style.css"
        assert "app.js" in html, "index.html 必须 script 引入 app.js"
        # 不在行内塞大段 <style>...</style>（避免重复样式）
        assert "<style" not in html, "index.html 禁止内嵌 <style>，样式已外置"
        # 脚本段只剩一个简洁入口
        assert html.count("<script") == 1, "index.html 应只保留一个 <script> 入口"


class TestIndexHtmlContract:
    """index.html 必填 UI 元素：表单 / 警示横幅 / 导出按钮 / iframe 响应式。"""

    @pytest.fixture(scope="class")
    def html(self) -> str:
        return INDEX_HTML.read_text(encoding="utf-8")

    def test_title_zh(self, html: str):
        """标题须用中文产品名（科务会口语）。"""
        assert "相似病历检索系统" in html, "index.html 标题缺中文产品名"

    def test_disclaimer_banner_present(self, html: str):
        """顶部红色警示横幅（决策参考 / 不作为诊断依据）。"""
        assert "disclaimer" in html, "index.html 缺 .disclaimer 警示样式 class"
        assert "不作为诊断依据" in html, "index.html 缺「不作为诊断依据」提示文案"
        assert "决策参考" in html, "index.html 缺「决策参考」表述"

    def test_search_form_present(self, html: str):
        """提交按钮 + 表单 + 关键字段（病案号 / 主诊 / 年龄 / 性别 / 出院日期）。"""
        assert 'id="search-form"' in html, "index.html 缺 #search-form"
        assert 'id="submit-btn"' in html, "index.html 缺提交按钮 #submit-btn"
        assert 'id="primary_diagnosis"' in html, "index.html 缺主诊 ICD-10 字段"
        assert 'id="age"' in html, "index.html 缺年龄字段"
        assert 'id="gender"' in html, "index.html 缺性别字段"
        assert 'id="discharge_date"' in html, "index.html 缺出院日期字段"
        assert 'id="k"' in html, "index.html 缺 k 字段"

    def test_labs_fieldset_optional(self, html: str):
        """检验数值放在 <details> 内可折叠（不影响必填校验）。"""
        assert "<details" in html, "index.html 应将检验字段折叠在 <details> 内"
        assert "lab_wbc" in html, "index.html 缺 WBC 检验字段"
        assert "lab_hgb" in html, "index.html 缺 HGB 检验字段"

    def test_export_button_present(self, html: str):
        """CSV 导出按钮（绑定 GET /search/{query_id}/export）。"""
        assert 'id="export-btn"' in html, "index.html 缺导出按钮 #export-btn"
        assert 'id="export-actions"' in html, "index.html 缺导出容器 #export-actions"
        # 文案必须明示 CSV（BOM）+ Excel 可直开
        assert "CSV" in html, "index.html 导出按钮须文案内含 CSV"
        assert "BOM" in html or "Excel" in html, "index.html 须提示 BOM / Excel 兼容"

    def test_results_table_present(self, html: str):
        """结果表 + 排名 / 病案号 / 距离 / 相似度 四列。"""
        assert 'id="results-table"' in html, "index.html 缺结果表 #results-table"
        for th in ("排名", "病案号", "距离", "相似度"):
            assert th in html, f"index.html 结果表缺列：{th}"

    def test_footer_note_present(self, html: str):
        """底部说明：本服务不写入 HIS / 留痕审计。"""
        assert "不写入 HIS" in html or "不直接写入 HIS" in html, (
            "index.html 底部说明须体现『不写入 HIS』"
        )

    def test_iframe_responsive_max_width(self, html: str):
        """iframe 嵌入最大宽度 900px（响应式）—— 样式在 style.css 里，HTML 引用即可。"""
        css = STYLE_CSS.read_text(encoding="utf-8")
        # 响应式关键：max-width: 900px
        assert re.search(r"max-width:\s*900", css), (
            "style.css 缺 max-width: 900px iframe 响应式断点"
        )


class TestStyleCssContract:
    """style.css 必备样式块：变量 / 表单 / 表格 / 警示色 / 响应式。"""

    @pytest.fixture(scope="class")
    def css(self) -> str:
        return STYLE_CSS.read_text(encoding="utf-8")

    @pytest.mark.parametrize(
        "selector",
        [
            ":root",
            ".disclaimer",
            ".bar-track",
            ".bar-fill",
            "table",
            ".error-banner",
            ".footer-note",
        ],
    )
    def test_required_selectors(self, css: str, selector: str):
        assert selector in css, f"style.css 缺必备选择器：{selector}"

    def test_warn_color_token(self, css: str):
        """警示红色用 CSS 变量统一管理，便于后续主题化。"""
        assert "--srs-warn" in css, "style.css 缺警示色 CSS 变量 --srs-warn"

    def test_no_hora_in_css(self, css: str):
        """上游开源项目名不应出现在产品代码中。"""
        assert not re.search(r"(?i)hora", css), "style.css 不应出现上游项目名"

    def test_no_x_inline_eval(self, css: str):
        """不允许内联脚本（CSS 上下文无关，但 grep 一致性）"""
        assert "<script" not in css and "</script" not in css


class TestAppJsContract:
    """app.js 必备逻辑：表单 POST /search → 渲染表格 → CSV 导出。"""

    @pytest.fixture(scope="class")
    def js(self) -> str:
        return APP_JS.read_text(encoding="utf-8")

    def test_fetch_search(self, js: str):
        assert 'fetch("/search"' in js or "fetch('/search'" in js, (
            "app.js 缺 POST /search 的 fetch"
        )

    def test_method_post(self, js: str):
        assert 'method: "POST"' in js or "method:'POST'" in js, (
            "app.js fetch 须为 POST"
        )

    def test_render_results_table(self, js: str):
        """结果行：rank / patient_id / distance / similarity。"""
        for token in ("rank", "patient_id", "distance", "similarity_pct"):
            assert token in js, f"app.js 缺字段引用：{token}"

    def test_export_endpoint(self, js: str):
        """导出 endpoint 拼成 /search/{query_id}/export?format=csv"""
        assert "/export" in js, "app.js 缺导出 /export 路径"
        assert "format=csv" in js or "format:" in js, (
            "app.js 导出须带 format=csv 查询参数"
        )

    def test_blob_download(self, js: str):
        """通过 blob URL + a.download 触发浏览器下载。"""
        assert "createObjectURL" in js, "app.js 缺 createObjectURL"
        assert "download" in js, "app.js 缺 download 属性"

    def test_validation(self, js: str):
        """客户端基础校验：必填项、年龄范围、性别。"""
        assert "primary_diagnosis" in js
        assert "age" in js and "120" in js
        assert ("M" in js and "F" in js)

    def test_no_hora_in_js(self, js: str):
        """上游开源项目名不应出现在 JS 代码中（避免暴露来源）。"""
        assert not re.search(r"(?i)hora", js), "app.js 不应出现上游项目名"


# ---------------------------------------------------------------------------
# ASGI 接入：FastAPI TestClient 验证 /web 路由真实返回
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fastapi_client():
    """构造 FastAPI TestClient；测试结束后关闭。"""
    # 切到项目根目录，避免相对路径 404
    os.chdir(str(ROOT))
    sys.path.insert(0, str(ROOT))
    try:
        from fastapi.testclient import TestClient  # noqa: WPS433 - 动态导入
        from src.api.app import create_app
        app = create_app()
        with TestClient(app) as client:
            yield client
    finally:
        try:
            sys.path.remove(str(ROOT))
        except ValueError:
            pass


class TestWebAsgiMounted:
    """FastAPI 应用挂载 /web 静态目录后，3 个资源真实可访问。"""

    def test_index_html_route(self, fastapi_client):
        resp = fastapi_client.get("/web/index.html")
        assert resp.status_code == 200, f"/web/index.html → {resp.status_code}"
        assert "相似病历检索系统" in resp.text

    def test_index_html_root(self, fastapi_client):
        """FastAPI StaticFiles(html=True) 会自动处理 index.html。"""
        resp = fastapi_client.get("/web/")
        assert resp.status_code == 200

    def test_style_css_route(self, fastapi_client):
        resp = fastapi_client.get("/web/style.css")
        assert resp.status_code == 200
        assert "--srs-primary" in resp.text

    def test_app_js_route(self, fastapi_client):
        resp = fastapi_client.get("/web/app.js")
        assert resp.status_code == 200
        assert 'fetch("/search"' in resp.text or "fetch('/search'" in resp.text

    def test_404_for_unknown_asset(self, fastapi_client):
        """不存在的静态资源返回 404（而非 200 HTML）。"""
        resp = fastapi_client.get("/web/does_not_exist.png")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# 全仓 grep：上游项目名污染检测
# ---------------------------------------------------------------------------


class TestNoRepoNameLeak:
    """整个 src/web 目录、README 与源码整体 grep：不出现上游开源项目名。"""

    @pytest.mark.parametrize(
        "path",
        [
            INDEX_HTML,
            STYLE_CSS,
            APP_JS,
        ],
    )
    def test_no_repo_name(self, path: Path):
        text = path.read_text(encoding="utf-8")
        # 使用 \b 单词边界，hora 不会误命中 honor / horace 等
        assert not re.search(r"(?i)\bhora\b", text), (
            f"{path.name} 不应出现灵感库项目名 hora"
        )

    def test_no_repo_name_in_project_root_readme(self):
        """校验项目子目录 README.md 不出现 hora。"""
        readme = ROOT / "README.md"
        if not readme.is_file():
            pytest.skip("README.md 尚未编写")
        text = readme.read_text(encoding="utf-8")
        # 只在非代码块外做严格命中（README 模板允许技术描述，但不许项目名）
        # 简单做法：直接 grep —— README 中出现 hora 即视为污染
        assert not re.search(r"(?i)\bhora\b", text), (
            "README.md 不应出现灵感库项目名 hora"
        )
