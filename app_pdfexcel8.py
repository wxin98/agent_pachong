"""
LangGraph 智能体网络：自动根据问题判断是应该搜新闻，还是直接爬网页。
Tavily 顶级搜索：能直接绕过所有反爬获取高质量英文/中文内容。
Crawl4AI + Scrapling 双核引擎：从去噪提纯到无头隐身，完美抗击 Cloudflare 和 DataDome 防火墙。
探路者并发架构：大模型看懂网页底层逻辑，自动推理出未来所有的分页链接，然后多线程暴力抓取。
动态元编程提取 (Dynamic Pydantic)：无论网页里是乱码还是火星文，只要大模型懂，就能实时生成极其规整的表格表头（CSV）并推送下载。
chainlit run app_pdfexcel8.py
阅读pdf、excel
"""

import os
import csv
import json
import time
import uuid
import traceback
import fitz  # PyMuPDF
import pandas as pd
import chainlit as cl
   


from typing import Annotated, Optional
from typing_extensions import TypedDict
from dotenv import load_dotenv
from tavily import TavilyClient
# LangChain / LangGraph
from langchain_community.chat_models import ChatTongyi
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver


# 爬虫组件
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode, ProxyConfig
from crawl4ai.content_filter_strategy import PruningContentFilter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
from scrapling.fetchers import StealthyFetcher

from urllib.parse import urljoin


import asyncio

from pydantic import BaseModel, Field, create_model
from typing import List, Dict, Any, Optional

# ==========================================
# 1. 动态环境配置
# ==========================================
load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")
if not api_key:
    raise ValueError("❌ 错误: 请在 .env 文件中配置 DASHSCOPE_API_KEY")
os.environ["DASHSCOPE_API_KEY"] = api_key

proxy_port = os.getenv("PROXY_PORT")
proxy_url = f"http://127.0.0.1:{proxy_port}" if proxy_port else None
if proxy_url:
    os.environ["HTTP_PROXY"] = proxy_url
    os.environ["HTTPS_PROXY"] = proxy_url

# ==========================================
# 2. 公共工具函数
# ==========================================
def _check_anti_bot(content: str, source: str) -> None:
    if not content or not content.strip():
        raise ValueError(f"{source} 提取到的正文为空。")
    text_lower = content.lower()
    if (
        "verifying you are human" in text_lower
        or "just a moment..." in text_lower
        or "checking your browser" in text_lower
        or ("cloudflare" in text_lower and len(content.strip()) < 500)
    ):
        raise ValueError(f"{source} 抓取到了反爬页面，被拦截！")
def parse_pdf(file_path: str) -> str:
    """提取 PDF 文件中的纯文本"""
    try:
        doc = fitz.open(file_path)
        text = ""
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text += f"\n--- 第 {page_num + 1} 页 ---\n"
            text += page.get_text()
            
        return text
    except Exception as e:
        return f"[PDF解析报错]: {str(e)}"

def parse_excel(file_path: str) -> str:
    """提取 Excel/CSV 并转为大模型易读的格式（带双保险兜底）"""
    import pandas as pd
    try:
        # 读取表格
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)
            
        # 【物理截断防御】：如果 Excel 超过 1000 行，强制截断，防止直接把大模型脑子撑爆
        if len(df) > 1000:
            df = df.head(1000)
            warning_msg = f"（⚠️ 注：表格过长，包含 {len(df)} 行以上数据，为保护内存，已截取前 1000 行）\n"
        else:
            warning_msg = ""
            
        # 尝试转为极其美观的 Markdown 表格
        try:
            return warning_msg + df.to_markdown(index=False)
        except ImportError:
            # 兜底：如果没有 tabulate 库，直接转成最原始的 CSV 纯文本结构，大模型照样能看懂！
            return warning_msg + df.to_csv(index=False)
            
    except Exception as e:
        return f"[Excel解析报错]: {str(e)}"
# ==========================================
# 3. 爬虫工具定义 (保持你的所有极客打印逻辑)
# ==========================================
@tool
async def scrape_with_crawl4ai(url: str) -> str:
    """使用 Crawl4AI 高级模式爬取网页内容（首选工具）。"""
    print(f"\n[Tool] 正在使用 Crawl4AI 爬取: {url} ...")
    try:
        browser_config = BrowserConfig(headless=True, java_script_enabled=True)
        prune_filter = PruningContentFilter(threshold=0.45, threshold_type="dynamic", min_word_threshold=5)
        md_generator = DefaultMarkdownGenerator(content_filter=prune_filter)

        run_config = CrawlerRunConfig(
            cache_mode=CacheMode.BYPASS,
            markdown_generator=md_generator,
            word_count_threshold=15,
            excluded_tags=[ "footer", "header", "aside"],# 删除了 "nav"，保留其他的去噪规则，这样大模型就能看到翻页链接了
            exclude_external_links=True,
            proxy_config=ProxyConfig(server=proxy_url) if proxy_url else None,
        )

        async with AsyncWebCrawler(config=browser_config) as crawler:
            result = await crawler.arun(url=url, config=run_config, magic=True)
            if not result.success:
                raise ValueError(f"爬取请求失败: {result.error_message}")

# ==========================================
            # 🛠️ 修复 Bug 1：智能回退机制，防止误杀 API 接口
            # ==========================================
            content = ""
            fit_md = result.markdown.fit_markdown if result.markdown else ""
            raw_md = result.markdown.raw_markdown if result.markdown else ""
            
            # 如果去噪后的文本太短（少于50字），很可能是纯 JSON 或短接口，强制降级使用原始文本
            if fit_md and len(fit_md.strip()) > 50:
                content = fit_md
                print("🕵️[Crawl4AI] 使用 fit_markdown（已过滤噪音）")
            elif raw_md:
                content = raw_md
                print("🕵️[Crawl4AI] fit_markdown 太短或为空，智能降级使用 raw_markdown")
            else:
                raise ValueError("Crawl4AI 未能生成任何 Markdown 内容。")

            print(f"🕵️[Crawl4AI 雷达] 抓取到 {len(content)} 字符")
            _check_anti_bot(content, "Crawl4AI")
            return content[:15000]

    except Exception as e:
        print(f"\n❌ [Crawl4AI 报错]: {str(e)}")
        return f"Crawl4AI 失败: {str(e)}。不要解释，立即直接调用 scrape_with_scrapling 工具重试！"

@tool
async def scrape_with_scrapling(url: str) -> str:
    """当 Crawl4AI 失败时使用的备用工具，最强反爬模式。"""
    print(f"\n[Tool] 正在使用 Scrapling StealthyFetcher 爬取: {url} ...")
    try:
        page = await StealthyFetcher.async_fetch(
            url, headless=True, network_idle=True, solve_cloudflare=True,
            block_webrtc=True, hide_canvas=True, google_search=True,
            timeout=90000, proxy=proxy_url,
        )
        content = page.get_all_text(strip=True)
        print(f"🕵️ [Scrapling 雷达] 实际抓取字符数: {len(content) if content else 0}")
        _check_anti_bot(content, "Scrapling")
        return content.strip()[:15000]
    except Exception as e:
        print(f"\n❌ [Scrapling 报错]: {str(e)}")
        return f"Scrapling 彻底失败: {str(e)}。不要再重试了，直接告诉用户无法抓取。"

@tool
def web_search(query: str) -> str:
    """
    顶级联网搜索引擎 (Tavily)。
    当你需要查找最新新闻、解决未知问题、或寻找高质量网页内容时，必须优先使用此工具！
    返回的结果不仅包含 URL，还包含提取出的网页正文(content)，很多时候你甚至不需要再额外调用爬虫工具。
    """

    
    print(f"\n[Tool] 正在使用 Tavily 搜索并提取: {query} ...")
    
    try:
        tavily_api_key = os.getenv("TAVILY_API_KEY")
        if not tavily_api_key:
            return "Tavily API Key 未配置，无法搜索。"
            
        # 初始化客户端
        client = TavilyClient(api_key=tavily_api_key)
        
        # search_depth="advanced" 会自动帮你深入网页抓取优质内容
        # max_results=3 限制返回 3 条高质量结果
        response = client.search(
            query=query, 
            search_depth="advanced", 
            max_results=3,
            include_raw_content=False # 设置为 False 以免内容太长撑爆 Token，默认的 content 字段已经足够精华
        )
        
        # 将结果精简，整理给大模型看
        results = []
        for res in response.get("results",[]):
            results.append({
                "title": res.get("title"),
                "url": res.get("url"),
                "content": res.get("content") # Tavily 已经贴心地把正文提取出来了！
            })
            
        print(f"✅ [Tavily 成功]: 找到了 {len(results)} 条深度结果。")
        return json.dumps(results, ensure_ascii=False, indent=2)
        
    except Exception as e:
        print(f"❌ [Tavily 报错]: {str(e)}")
        return f"搜索失败: {str(e)}。不要再次搜索了，直接回复用户。"
    
# ==========================================
# 💎 新增功能：结构化数据提取引擎
# ==========================================

# ==========================================
# 💎 究极形态：动态 Pydantic + 高并发异步提取引擎
# ==========================================


# 1. 定义用来“画图纸”的内置模具
class FieldDef(BaseModel):
    field_name: str = Field(description="英文变量名（必须纯英文、小写、下划线），例如 book_name, price")
    field_type: str = Field(description="字段数据类型，必须且只能是这四个之一：'string', 'integer', 'float', 'boolean'")
    description: str = Field(description="该字段的详细中文描述和提取标准")

class SchemaDef(BaseModel):
    fields: List[FieldDef] = Field(description="根据用户需求分析出的，需要提取的字段定义列表")

# 2. 动态高并发提取工具
@tool
async def extract_structured_data(start_url: str, goal: str, max_pages: int = 5) -> str:
    """
    支持【动态数据类型】和【高并发异步自动翻页】的万能结构化提取工具。
   【重要指令】：只用于抓取真实的互联网网页！
    参数 start_url: 必须是以 http:// 或 https:// 开头的合法网址！绝对、严禁传入本地文件名或文件路径！
    参数 goal: 提取目标。
    参数 max_pages: 最大并发抓取页数。
    """
    max_pages = min(max_pages, 20) # 并发速度快，允许最大 20 页
    print(f"\n[Tool] 🚀 启动【动态高并发引擎】，目标: {goal}，最大并发页数: {max_pages} ...")

    # ==========================================
    # 🌟 阶段一：动态生成底层数据模具 (Schema)
    # ==========================================
    print("🧠 [动态引擎] 正在根据需求，实时构建 Pydantic 模具...")
    schema_builder_llm = llm.with_structured_output(SchemaDef)
    schema_prompt = f"目标：{goal}。\n请设计一个 JSON Schema 来存放这些数据，判断合理的字段类型(如价格用float)。"
    
    try:
        schema_def = await schema_builder_llm.ainvoke(schema_prompt)
        print("✅ [动态引擎] 模具设计完成：")
        for f in schema_def.fields:
            print(f"   - {f.field_name} ({f.field_type}): {f.description}")
    except Exception as e:
        return f"动态模具设计失败: {str(e)}，请提示用户简化目标。"

    # 元编程：实时创建基础动态类 DynamicItem
    type_mapping = {"string": str, "integer": int, "float": float, "boolean": bool}
    dynamic_fields = {f.field_name: (type_mapping.get(f.field_type.lower(), str), Field(description=f.description)) for f in schema_def.fields}
    DynamicItem = create_model("DynamicItem", **dynamic_fields)
    
    # 元编程：创建探路者专用的外壳 (带预测链接功能)
    DynamicProbeResult = create_model(
        "DynamicProbeResult",
        items=(List[DynamicItem], Field(description="第1页提取到的结构化数据列表")),
        predicted_next_urls=(List[str], Field(description=f"【最高指令】你必须观察下一页链接(如 /page/2/)，运用数学规律，强行推导出后续 {max_pages-1} 页的 URL 完整列表！例如：['/page/2/', '/page/3/', ..., '/page/{max_pages}/']。绝对不能只返回 1 个，必须把数组填满！"))
    )
    
    # 元编程：创建并发专用的外壳 (纯数据)
    DynamicConcurrentResult = create_model(
        "DynamicConcurrentResult",
        items=(List[DynamicItem], Field(description="当前页提取到的数据列表"))
    )

    probe_llm = llm.with_structured_output(DynamicProbeResult)
    concurrent_llm = llm.with_structured_output(DynamicConcurrentResult)

    all_extracted_items =[]

    # ==========================================
    # 🌟 阶段二：探路者 (抓取第 1 页并预测后续 URL)
    # ==========================================
    print(f"\n👉 [探路者] 正在深入抓取第 1 页: {start_url}")
    content_page_1 = ""
    try:
        browser_config = BrowserConfig(headless=True, java_script_enabled=True)
        run_config = CrawlerRunConfig(cache_mode=CacheMode.BYPASS, proxy_config=ProxyConfig(server=proxy_url) if proxy_url else None)
        async with AsyncWebCrawler(config=browser_config) as crawler:
            result = await crawler.arun(url=start_url, config=run_config, magic=True)
            if result.success and result.markdown and result.markdown.raw_markdown:
                content_page_1 = result.markdown.raw_markdown
    except Exception as e:
        print(f"🕵️ Crawl4AI 探路失败，降级使用 Scrapling... ({str(e)})")
        try:
            content_page_1 = await scrape_with_scrapling.ainvoke({"url": start_url})
        except Exception:
            pass

    if not content_page_1 or "彻底失败" in content_page_1:
        return "第 1 页抓取彻底失败，无法提取数据。"

    print(f"🧠 [探路者] 正在严格解析第 1 页，并推理后续 {max_pages-1} 页并发链接...")
    prompt_1 = f"""目标：{goal}
🚨 强制要求：严格按照 JSON Schema 提取数据！
🚨 数学推理指令：如果网页底部有指向下一页的链接（如 /page/2/ 或 ?p=2），你必须运用规律，把从第 2 页到第 {max_pages} 页的所有 URL 路径全部推导生成出来，存入 predicted_next_urls。必须生成包含 {max_pages-1} 个链接的完整列表！
文本：
{content_page_1[:15000]}""" # 把文本截断减到 15000，稍微给大模型提提速
    
    try:
        probe_result = await probe_llm.ainvoke(prompt_1)
        all_extracted_items.extend(probe_result.items)
        print(f"✅ 第 1 页提取成功！获取 {len(probe_result.items)} 条完美校验数据。")
        
        # 智能拼接获取绝对 URL 并去重
        target_urls = [urljoin(start_url, u) for u in probe_result.predicted_next_urls]
        target_urls = list(dict.fromkeys(target_urls))[:max_pages-1]
        
        if not target_urls:
            print("🛑 探路者未预测出后续规律，单页提取结束。")
        else:
            print(f"⚡ [并发激活] 成功预测出 {len(target_urls)} 个并发目标：{target_urls}")
    except Exception as e:
        print(f"⚠️ 探路者解析异常: {str(e)}")
        target_urls =[]

    # ==========================================
    # 🌟 阶段三：影分身并发抓取 (asyncio.gather)
    # ==========================================
    if target_urls:
        semaphore = asyncio.Semaphore(3) # 最大并发数为 3
        
        async def fetch_and_parse(url: str, page_idx: int):
            async with semaphore:
                print(f"🚄 [并发协程 {page_idx}] 启动秒抓: {url}")
                try:
                    async with AsyncWebCrawler(config=BrowserConfig(headless=True)) as c:
                        res = await c.arun(url=url, config=CrawlerRunConfig(magic=True, cache_mode=CacheMode.BYPASS, proxy_config=ProxyConfig(server=proxy_url) if proxy_url else None))
                        page_content = res.markdown.raw_markdown if res.success and res.markdown else ""
                        
                    if not page_content:
                        return[]
                        
                    prompt = f"目标：{goal}\n🚨 强制指令：严格按 Schema 提取本页数据！\n文本：\n{page_content[:10000]}"
                    parsed = await concurrent_llm.ainvoke(prompt)
                    print(f"✅ [并发协程 {page_idx}] 提取完毕，获取 {len(parsed.items)} 条数据。")
                    return parsed.items
                except Exception as e:
                    print(f"⚠️ [并发协程 {page_idx}] 崩溃: {e}")
                    return []

        tasks =[fetch_and_parse(u, idx + 2) for idx, u in enumerate(target_urls)]
        start_time = time.time()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        print(f"⏱️ 并发任务全部结束！并发耗时: {time.time() - start_time:.2f} 秒")
        
        for res_items in results:
            if isinstance(res_items, list):
                all_extracted_items.extend(res_items)

    # ==========================================
    # 🌟 收尾阶段：生成极其整洁的 CSV 和 JSON
    # ==========================================
    if not all_extracted_items:
        return "未能提取到任何有效数据。"


    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_data")
    os.makedirs(output_dir, exist_ok=True)
    timestamp = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
    json_path = os.path.join(output_dir, f"提取结果_{timestamp}.json")
    csv_path  = os.path.join(output_dir, f"提取结果_{timestamp}.csv")

    dumped_items = [item.model_dump() for item in all_extracted_items]
    
    with open(json_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(dumped_items, ensure_ascii=False, indent=2))

    if dumped_items:
        headers = list(dumped_items[0].keys())
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(dumped_items)

    import chainlit as cl
    cl.user_session.set("pending_files", {
        "csv_path":  csv_path,
        "json_path": json_path,
        "timestamp": timestamp,
        "count":     len(all_extracted_items),
        "pages":     len(target_urls) + 1,
    })

    return f"已成功生成包含 {len(all_extracted_items)} 条高精度数据的文件。请只回复任务完成，不要列举数据。"
# ==========================================
# 4. LangGraph 核心图谱
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

tools = [scrape_with_crawl4ai, scrape_with_scrapling, web_search,extract_structured_data]
llm = ChatTongyi(model="qwen-max", timeout=60)
llm_with_tools = llm.bind_tools(tools)

async def chatbot_node(state: AgentState):
    messages =[
        SystemMessage(content="""你是一个顶级的 AI 研究员兼网页分析专家。你拥有强大的工具组合，请严格遵守以下逻辑：
1. 【工作流】：当用户提出一个问题但没有提供网址时，你应先使用 `web_search` 搜索相关信息，获取到网址(URL)后，必须挑选最相关的一两个URL，主动调用 `scrape_with_crawl4ai` 去深度阅读原文，最后再回答用户。
2. 【最高指令】：只能基于工具返回的文本来回答问题，绝对禁止使用你自己的历史训练数据编造！
3. 如果工具调用失败，立刻换其他工具或尝试其他关键词。
4. 不要解释你调用了哪个工具，回答时排版要精美（使用 Markdown），并在关键数据后附带来源网址。
5. 【混合任务处理（修复指令）】：如果你同时处理了多个不同类型的任务，请正常用文字回答“问答类/总结类”任务的结果。但是对于生成了 CSV/JSON 文件的“大规模结构化提取”任务，你只需提示“数据提取完毕，文件已发至前端”，**绝对不要**把文件里成百上千条的数据打印在聊天框里凑字数！
6. 【本地文件处理最高法则】：如果上下文中已经包含了【用户上传的文档】内容，说明你已经看到了文件数据！请直接基于上下文中的数据进行计算、推理或总结。绝对禁止将文件名（如 .xlsx, .pdf, .csv）当作 URL 传给任何爬虫或提取工具""")
    ] + state["messages"]
    response = await llm_with_tools.ainvoke(messages)
    return {"messages":[response]}

graph_builder = StateGraph(AgentState)
graph_builder.add_node("chatbot", chatbot_node)
graph_builder.add_node("tools", ToolNode(tools))
graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges("chatbot", tools_condition)
graph_builder.add_edge("tools", "chatbot")

memory = MemorySaver()
agent_executor = graph_builder.compile(checkpointer=memory)

# ==========================================
# 5. Chainlit UI 交互流
# ==========================================
@cl.on_chat_start
async def on_chat_start():
    # 修复 Chainlit 2.10.x 线程恢复 null 崩溃 bug
    await cl.ChatSettings([]).send()   # 初始化 settings，避免 null
    await cl.Message(
        content="👋 **欢迎使用 Web Scraping Agent (Qwen-Max 版)**!\n\n我是一个具备强力穿透防爬机制的网页分析智能体。我可以为你抓取、提纯并总结任意网页内容。\n\n👉 *请发送一个网址或者模糊信息开始测试。*"
    ).send()

@cl.on_message
async def main(message: cl.Message):
    thread_id = cl.user_session.get("id") or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    cl.user_session.set("pending_files", None)

    # ========================================================
    # 🌟 新增：拦截附件并进行文档解析！
    # ========================================================
    attached_content = ""
    if message.elements:
        for element in message.elements:
            # Chainlit 会把上传的文件缓存在本地，路径就是 element.path
            file_path = element.path
            file_name = element.name.lower()
            
            await cl.Message(content=f"⚙️ 正在努力解析文件: `{element.name}`...").send()
            
            if file_name.endswith('.pdf'):
                parsed_text = parse_pdf(file_path)
                attached_content += f"\n\n【用户上传的 PDF 文档：{element.name}】\n{parsed_text}"
            
            elif file_name.endswith(('.xlsx', '.xls', '.csv')):
                parsed_text = parse_excel(file_path)
                attached_content += f"\n\n【用户上传的表格文档：{element.name}】\n{parsed_text}"
            
            elif file_name.endswith(('.txt', '.md', '.json')):
                # 纯文本直接读取
                with open(file_path, 'r', encoding='utf-8') as f:
                    attached_content += f"\n\n【用户上传的文本：{element.name}】\n{f.read()}"
            else:
                await cl.Message(content=f"⚠️ 暂不支持解析此类型的文件: {element.name}").send()

    # 拼装最终发给大模型的 Prompt
    final_prompt = message.content
    if attached_content:
        # 为了防止超长文件把 Token 撑爆，我们暂时加一个 3 万字的物理截断
        # 后续如果搞 RAG 就可以不用截断了
        if len(attached_content) > 30000:
            await cl.Message(content="⚠️ 提示：文档内容过长，为防止内存溢出，已自动截取前 3 万字供大模型阅读。").send()
        final_prompt += f"\n\n=====================\n以下是用户提供的附件资料，请结合上述问题进行回答：\n{attached_content[:30000]}"

    async with cl.Step(name="Agent 调度中...", type="run") as step:
        step.output = "正在分析指令与阅读文件..."
        try:
            # 🌟 注意：这里把发给大模型的 content 换成了拼接好文件的 final_prompt
            async for event in agent_executor.astream(
                {"messages": [HumanMessage(content=final_prompt)]},
                config=config,
                stream_mode="updates"
            ):
                for node_name, node_data in event.items():
                    if node_name == "chatbot":
                        step.output = "大模型正在思考..."
                    elif node_name == "tools":
                        tool_msg = node_data["messages"][-1]
                        await cl.Message(
                            author="系统通知",
                            content=f"🛠️ 工具 `{tool_msg.name}` 返回了 `{len(tool_msg.content)}` 个字符。"
                        ).send()
                        step.output = "工具执行完毕..."

            step.output = "任务完成！"

        except Exception as agent_err:
            print(f"⚠️ Agent 执行异常: {agent_err}")
            step.output = f"Agent 异常: {agent_err}"

    # ... 下方保留你原来发送 CSV 卡片和回复文本的代码（不要动）...
    
    # 核心修复：检查是否有挂起的文件需要发送（照常保留）
    pending = cl.user_session.get("pending_files")
    if pending:
        try:
            elements =[
                cl.File(
                    name=f"提取结果_{pending['timestamp']}.csv",
                    path=pending["csv_path"],
                    mime="text/csv",
                    display="inline",
                ),
                cl.File(
                    name=f"数据源码_{pending['timestamp']}.json",
                    path=pending["json_path"],
                    mime="application/json",
                    display="inline",
                ),
            ]
            await cl.Message(
                content=f"🎉 **数据提取完成！** 共抓取了 {pending['pages']} 页，"
                        f"获取 **{pending['count']}** 条数据。\n\n"
                        f"👇 请点击下方文件卡片进行下载：",
                elements=elements,
            ).send()
            print("✅ 文件已成功推送到前端 UI")
        except Exception as send_err:
            print(f"⚠️ 发送文件失败: {send_err}")
        finally:
            cl.user_session.set("pending_files", None)

    # 发送 agent 文字回复 (保持原样)
    try:
        state = agent_executor.get_state(config)
        final_message = state.values["messages"][-1].content
        if final_message:
            await cl.Message(content=final_message).send()
    except Exception:
        pass