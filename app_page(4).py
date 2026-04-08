"""
网页爬取与问答智能体 —— Web UI 惊艳版
基于 Qwen-Max + LangGraph + Crawl4AI + Scrapling + Chainlit

说明：底层引擎与最终版 CLI 100% 一致，仅替换了交互展现层。
chainlit run app_page(4).py -w
"""

import os
import json
import time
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

            content = ""
            if result.markdown and result.markdown.fit_markdown:
                content = result.markdown.fit_markdown
                print("🕵️[Crawl4AI] 使用 fit_markdown（已过滤噪音）")
            elif result.markdown and result.markdown.raw_markdown:
                content = result.markdown.raw_markdown
                print("🕵️[Crawl4AI] fit_markdown 为空，降级使用 raw_markdown")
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
class DataItem(BaseModel):
    name: str = Field(description="提取到的核心实体名称，例如新闻标题、商品名、名言内容等")
    attributes: Dict[str, Any] = Field(description="该实体的相关属性键值对，例如 {'链接': 'http...', '得分': 99, '作者': '马斯克'}")

class ExtractionResult(BaseModel):
    items: List[DataItem] = Field(description="当前页提取到的结构化数据列表")
    next_page_url: Optional[str] = Field(default=None, description="【关键】网页中指向'下一页(Next/Older)'的超链接(href)。如果没有下一页或找不到，必须留空为 null")

# 2. 升级版提取工具 (内置深挖循环机制)
# 2. 升级版提取工具 (内置深挖循环机制 + 原始DOM抓取)
@tool
async def extract_structured_data(start_url: str, goal: str, max_pages: int = 3) -> str:
    """
    支持自动翻页的结构化数据提取工具。
    """
    print(f"\n[Tool] 🚀 启动【分页提取引擎】，目标: {goal}，计划抓取最大页数: {max_pages} ...")
    
    all_extracted_items =[]
    current_url = start_url
    extractor_llm = llm.with_structured_output(ExtractionResult)
    
    for page_num in range(1, max_pages + 1):
        print(f"\n👉 [分页引擎] 正在深入抓取第 {page_num} 页: {current_url}")
        
        content = ""
        try:
            # 【核心修复】：为数据提取专门配置爬虫，绝对不用 PruningContentFilter！
            browser_config = BrowserConfig(headless=True, java_script_enabled=True)
            run_config = CrawlerRunConfig(
                cache_mode=CacheMode.BYPASS,
                proxy_config=ProxyConfig(server=proxy_url) if proxy_url else None,
            )
            
            async with AsyncWebCrawler(config=browser_config) as crawler:
                result = await crawler.arun(url=current_url, config=run_config, magic=True)
                
                if result.success and result.markdown and result.markdown.raw_markdown:
                    # 必须取 raw_markdown，保留所有 a 标签和翻页 href 链接！
                    content = result.markdown.raw_markdown
                    print(f"🕵️[分页引擎] 成功获取原始 Markdown，长度: {len(content)}")
                else:
                    raise ValueError("Crawl4AI 未抓取到有效内容")
                    
        except Exception as e:
            print(f"🕵️ Crawl4AI 失败，降级使用 Scrapling 抓取... ({str(e)})")
            # 降级依然调用 Scrapling，因为 Scrapling 默认返回所有文本
            content = await scrape_with_scrapling.ainvoke({"url": current_url})
            if "彻底失败" in content:
                print(f"⚠️ 第 {page_num} 页抓取彻底失败，终止后续翻页。")
                break

        print(f"🧠 [分页引擎] 正在解析第 {page_num} 页数据并寻找下一页链接...")
        prompt = f"目标：{goal}\n\n请提取所需数据。仔细检查文本底部的链接，如果有指向'下一页(Next/Older)'的路径或链接，请提取到 next_page_url 字段中。\n\n网页文本：\n{content[:20000]}"
        
        try:
            result = await extractor_llm.ainvoke(prompt)
            all_extracted_items.extend(result.items)
            print(f"✅ 第 {page_num} 页提取成功！获取到 {len(result.items)} 条数据。")
            
            # 检查是否需要翻页
            if not result.next_page_url or str(result.next_page_url).strip() == "" or str(result.next_page_url).lower() == "none":
                print("🛑 未在页面中找到'下一页'链接，可能是最后一页，自动结束翻页。")
                break
                
            next_url = urljoin(current_url, result.next_page_url)
            
            if next_url == current_url:
                print("🛑 发现死循环翻页链接，自动结束。")
                break
                
            current_url = next_url
            
        except Exception as e:
            print(f"⚠️ 结构化解析异常: {str(e)}")
            break
            
    if not all_extracted_items:
        return "未能提取到任何有效数据，请检查网址或更改提取目标。"
        
    json_str = json.dumps([item.model_dump() for item in all_extracted_items], ensure_ascii=False, indent=2)
# ==========================================
    # 🌟 新增：将完整数据自动保存到本地的 output_data 文件夹
    # ==========================================
    # 1. 自动创建一个专属的数据文件夹（如果不存在的话）
    output_dir = "output_data"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. 将文件路径指向这个子文件夹
    file_name = os.path.join(output_dir, f"爬取结果_{int(time.time())}.json")
    
    try:
        with open(file_name, "w", encoding="utf-8") as f:
            f.write(json_str)
        print(f"💾 数据已自动保存到本地文件: {file_name}")
    except Exception as e:
        print(f"⚠️ 保存文件失败: {e}")

    # 给大模型的最终回报
    return f"翻页提取完美成功！共抓取了 {page_num} 页，获取 {len(all_extracted_items)} 条数据。请将以下 JSON 完整无缺地展示给用户，绝对不能截断：\n```json\n{json_str}\n```"
# ==========================================
# 4. LangGraph 核心图谱
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

tools = [scrape_with_crawl4ai, scrape_with_scrapling, web_search,extract_structured_data]
llm = ChatTongyi(model="qwen-max")
llm_with_tools = llm.bind_tools(tools)

async def chatbot_node(state: AgentState):
    messages =[
        SystemMessage(content="""你是一个顶级的 AI 研究员兼网页分析专家。你拥有强大的工具组合，请严格遵守以下逻辑：
1. 【工作流】：当用户提出一个问题但没有提供网址时，你应先使用 `web_search` 搜索相关信息，获取到网址(URL)后，必须挑选最相关的一两个URL，主动调用 `scrape_with_crawl4ai` 去深度阅读原文，最后再回答用户。
2. 【最高指令】：只能基于工具返回的文本来回答问题，绝对禁止使用你自己的历史训练数据编造！
3. 如果工具调用失败，立刻换其他工具或尝试其他关键词。
4. 不要解释你调用了哪个工具，回答时排版要精美（使用 Markdown），并在关键数据后附带来源网址。
5. 【最高警告】：如果工具返回了 JSON 数据列表，你必须原封不动、完整无缺地把所有数据输出给用户！绝对禁止省略、截断、或回复“只展示部分数据”。用户需要看到每一条记录！""")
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
    await cl.Message(
        content="👋 **欢迎使用 Web Scraping Agent (Qwen-Max 版)**!\n\n我是一个具备强力穿透防爬机制的网页分析智能体。我可以为你抓取、提纯并总结任意网页内容。\n\n👉 *请发送一个网址或者模糊信息开始测试。*"
    ).send()

@cl.on_message
async def main(message: cl.Message):
    thread_id = cl.user_session.get("id")
    config = {"configurable": {"thread_id": thread_id}}
    
    async with cl.Step(name="Agent 调度中...", type="run") as step:
        step.output = "正在分析指令..."
        
        # 实时流式读取 Agent 的工作状态
        async for event in agent_executor.astream({"messages": [HumanMessage(content=message.content)]}, config=config, stream_mode="updates"):
            for node_name, node_data in event.items():
                if node_name == "chatbot":
                    step.output = "大模型正在生成最终回答..."
                elif node_name == "tools":
                    # 获取工具调用的结果，并在 UI 上展示提示
                    tool_msg = node_data["messages"][-1]
                    await cl.Message(
                        author="系统通知",
                        content=f"🛠️ 已完成爬取: 工具 `{tool_msg.name}` 成功返回了 `{len(tool_msg.content)}` 个字符的正文。"
                    ).send()
                    step.output = "网页内容获取成功，返回给大模型..."
        
        step.output = "任务完成！"
    
    # 提取最终回答并发送给用户
    state = agent_executor.get_state(config)
    final_message = state.values["messages"][-1].content
    await cl.Message(content=final_message).send()