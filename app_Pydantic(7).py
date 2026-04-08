"""
异步双重底层爬虫引擎（Crawl4AI + Stealth Scrapling 防封锁）
AI 全网自动搜索机制（Tavily 穿透查询）
全自动分页与深度探索机制
现代化的 React 级前端卡片交互与本地文件系统
Pydantic 元编程提取器（动态造模具 + 强校验清洗）
chainlit run app_Pydantic(7).py
"""

import os
import csv
import json
import time
import uuid
import traceback
import chainlit as cl

from typing import Annotated, Optional
from typing_extensions import TypedDict
from dotenv import load_dotenv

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
from pydantic import BaseModel, Field
from typing import List, Dict, Any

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
    from tavily import TavilyClient
    import os
    import json
    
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

import json
from urllib.parse import urljoin
from pydantic import BaseModel, Field
from typing import List, Dict, Any

# ==========================================
# 💎 终极功能：支持自动翻页的结构化数据提取引擎
# ==========================================

# 1. 升级版数据模具 (增加下一页URL识别)
# ==========================================
# 💎 究极形态：动态 Pydantic 万能结构化提取引擎
# ==========================================
import json
from urllib.parse import urljoin
from pydantic import BaseModel, Field, create_model
from typing import List, Dict, Any, Optional

# 1. 定义用来“画图纸”的内置模具
class FieldDef(BaseModel):
    field_name: str = Field(description="英文变量名（必须纯英文、小写、下划线），例如 book_name, price, publish_year")
    field_type: str = Field(description="字段数据类型，必须且只能是这四个之一：'string', 'integer', 'float', 'boolean'")
    description: str = Field(description="该字段的详细中文描述和提取标准，例如 '书本的真实售价，如果不带价格则为 0.0'")

class SchemaDef(BaseModel):
    fields: List[FieldDef] = Field(description="根据用户需求分析出的，需要提取的字段定义列表")

# 2. 动态提取工具
@tool
async def extract_structured_data(start_url: str, goal: str, max_pages: int = 3) -> str:
    """
    支持【动态数据类型】和【自动翻页】的万能结构化提取工具。
    当用户要求提取数据时，必须调用此工具！
    """
    max_pages = min(max_pages, 10)
    print(f"\n[Tool] 🚀 启动【动态分页提取引擎】，目标: {goal} ...")

    # ==========================================
    # 🌟 阶段一：动态生成数据模具 (Schema)
    # ==========================================
    print("🧠 [动态引擎] 正在根据用户需求，实时构建底层 Pydantic 模具...")
    schema_builder_llm = llm.with_structured_output(SchemaDef)
    schema_prompt = f"用户的数据提取目标是：{goal}。\n请你分析这个目标，设计一个完美的 JSON Schema 结构来存放这些数据。注意判断合理的字段类型（比如价格应该是 float，年份应该是 integer）。"
    
    try:
        schema_def = await schema_builder_llm.ainvoke(schema_prompt)
        print("✅ [动态引擎] 模具图纸设计完成：")
        for f in schema_def.fields:
            print(f"   - {f.field_name} ({f.field_type}): {f.description}")
    except Exception as e:
        return f"动态模具设计失败: {str(e)}，请提示用户简化提取目标。"

    # ==========================================
    # 🌟 阶段二：使用元编程生成真实的 Python 类
    # ==========================================
    type_mapping = {
        "string": str,
        "integer": int,
        "float": float,
        "boolean": bool
    }
    
    # 组装动态字段字典
    dynamic_fields = {}
    for f in schema_def.fields:
        py_type = type_mapping.get(f.field_type.lower(), str)
        # Pydantic 动态字段格式: (类型, Field(描述))
        dynamic_fields[f.field_name] = (py_type, Field(description=f.description))
        
    # 在内存中瞬间创建一个名为 DynamicItem 的类！
    DynamicItem = create_model("DynamicItem", **dynamic_fields)
    
    # 将它包装进带翻页功能的最终结果类中
    DynamicExtractionResult = create_model(
        "DynamicExtractionResult",
        items=(List[DynamicItem], Field(description="当前页提取到的结构化数据列表")),
        next_page_url=(Optional[str], Field(default=None, description="网页中指向'下一页(Next)'的超链接，没有则留空"))
    )

    # 绑定最终模具
    extractor_llm = llm.with_structured_output(DynamicExtractionResult)

    # ==========================================
    # 🌟 阶段三：正式开始翻页抓取与灌装数据
    # ==========================================
    all_extracted_items =[]
    current_url = start_url
    visited_urls = {start_url}

    for page_num in range(1, max_pages + 1):
        print(f"\n👉 [动态引擎] 正在深入抓取第 {page_num} 页: {current_url}")
        content = ""

        try:
            # 使用 Crawl4AI 获取 raw_markdown (保留翻页链接)
            browser_config = BrowserConfig(headless=True, java_script_enabled=True)
            run_config = CrawlerRunConfig(
                cache_mode=CacheMode.BYPASS,
                proxy_config=ProxyConfig(server=proxy_url) if proxy_url else None,
            )
            async with AsyncWebCrawler(config=browser_config) as crawler:
                result = await crawler.arun(url=current_url, config=run_config, magic=True)
                if result.success and result.markdown and result.markdown.raw_markdown:
                    content = result.markdown.raw_markdown
                else:
                    raise ValueError("未抓取到有效内容")
        except Exception as e:
            print(f"🕵️ Crawl4AI 失败，降级使用 Scrapling... ({str(e)})")
            try:
                content = await scrape_with_scrapling.ainvoke({"url": current_url})
            except Exception:
                break

        if not content or "彻底失败" in content:
            break

        print(f"🧠[动态引擎] 正在使用动态模具严格解析第 {page_num} 页数据...")
        prompt = f"""提取目标：{goal}
🚨 强制要求：严格按照我给你的 JSON Schema 格式提取数据！如果是 float 或 integer 类型，必须提取纯数字！
检查页面底部，若有'下一页(Next)'链接，提取到 next_page_url 中。
网页文本：
{content[:20000]}"""

        try:
            extraction = await extractor_llm.ainvoke(prompt)
            all_extracted_items.extend(extraction.items)
            print(f"✅ 第 {page_num} 页提取成功！获取到 {len(extraction.items)} 条完美校验的数据。")

            if not extraction.next_page_url or str(extraction.next_page_url).strip().lower() in ("", "none"):
                break

            next_url = urljoin(current_url, extraction.next_page_url)
            if next_url in visited_urls:
                break
            visited_urls.add(next_url)
            current_url = next_url

        except Exception as e:
            print(f"⚠️ 动态结构解析失败 (可能是遇到无法转换的数据类型): {str(e)}")
            break

    # ==========================================
    # 🌟 收尾阶段：生成极度扁平、干净的 CSV 和 JSON
    # ==========================================
    if not all_extracted_items:
        return "未能提取到任何有效数据。"

    import time, os, uuid, csv
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_data")
    os.makedirs(output_dir, exist_ok=True)
    timestamp = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
    json_path = os.path.join(output_dir, f"提取结果_{timestamp}.json")
    csv_path  = os.path.join(output_dir, f"提取结果_{timestamp}.csv")

    # 写 JSON (现在是极其整洁的平面结构，再也没有讨厌的 attributes 层级了！)
    dumped_items = [item.model_dump() for item in all_extracted_items]
    with open(json_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(dumped_items, ensure_ascii=False, indent=2))

    # 写 CSV (表头就是大模型刚才动态想出来的英文变量名！)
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
        "pages":     page_num,
    })

    return f"已成功生成包含 {len(all_extracted_items)} 条高精度数据的文件。请回复任务完成即可。"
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
5. 【混合任务处理（修复指令）】：如果你同时处理了多个不同类型的任务，请正常用文字回答“问答类/总结类”任务的结果。但是对于生成了 CSV/JSON 文件的“大规模结构化提取”任务，你只需提示“数据提取完毕，文件已发至前端”，**绝对不要**把文件里成百上千条的数据打印在聊天框里凑字数！""")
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
    # ========================================================
    # 🌟 新增功能：拦截并解析用户上传的附件 (修复读取 Bug 版)
    # ========================================================
    attached_file_text = ""
    
    if message.elements:
        for element in message.elements:
            # 判断如果是带有 path 的文件类型
            if hasattr(element, "path") and element.path:
                try:
                    # 使用 open 去读取临时路径中的文件内容，加入 errors="ignore" 防止乱码报错
                    with open(element.path, "r", encoding="utf-8", errors="ignore") as f:
                        file_content = f.read()
                        
                    attached_file_text += f"\n\n📎【用户上传了文件: {element.name}】\n文件内容如下:\n{file_content[:20000]}\n"
                    print(f"✅ 成功读取附件: {element.name}，字符数: {len(file_content)}")
                except Exception as e:
                    print(f"⚠️ 读取附件失败: {e}")
                    
    # 组装最终发送给大模型的内容
    final_user_prompt = message.content
    if attached_file_text:
        final_user_prompt += f"\n\n请结合我上传的文件内容来完成任务。{attached_file_text}"

    # ========================================================
    # 下方为原有的调度逻辑 (保持不变即可)
    # ========================================================
    thread_id = cl.user_session.get("id") or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    
    cl.user_session.set("pending_files", None)

    async with cl.Step(name="Agent 调度中...", type="run") as step:
        step.output = "正在分析指令与附件..."
        try:
            # 🌟 记得传给大模型的是 final_user_prompt
            async for event in agent_executor.astream(
                {"messages": [HumanMessage(content=final_user_prompt)]},
                config=config,
                stream_mode="updates"
            ):
                for node_name, node_data in event.items():
                    if node_name == "chatbot":
                        step.output = "大模型正在生成最终回答..."
                    elif node_name == "tools":
                        tool_msg = node_data["messages"][-1]
                        await cl.Message(
                            author="系统通知",
                            content=f"🛠️ 工具 `{tool_msg.name}` 返回了 `{len(tool_msg.content)}` 个字符。"
                        ).send()
                        step.output = "网页内容获取成功，返回给大模型..."

            step.output = "任务完成！"

        except Exception as agent_err:
            print(f"⚠️ Agent 执行异常: {agent_err}")
            step.output = f"Agent 异常: {agent_err}"

    # 检查并发送可能生成的抓取数据文件 (保持原样)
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