"""
网页爬取与问答智能体 —— Web UI 惊艳版
基于 Qwen-Max + LangGraph + Crawl4AI + Scrapling + Chainlit

说明：底层引擎与最终版 CLI 100% 一致，仅替换了交互展现层。
chainlit run app_ui(1).py -w
"""

import os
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
            excluded_tags=["nav", "footer", "header", "aside"],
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

# ==========================================
# 4. LangGraph 核心图谱
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

tools = [scrape_with_crawl4ai, scrape_with_scrapling]
llm = ChatTongyi(model="qwen-max")
llm_with_tools = llm.bind_tools(tools)

async def chatbot_node(state: AgentState):
    messages =[
        SystemMessage(content="""你是一个顶级的网页分析专家。严格遵守以下规则：
1. 必须优先使用工具抓取网页内容。
2. 【最高指令】：你只能基于工具抓取返回的文本来回答问题！如果抓取的内容中没有包含用户需要的具体数据，你必须如实回答"网页中未找到"。
3. 绝对禁止使用你自己的历史训练数据来补充、编造答案！
4. 不要解释你调用了哪个工具，直接给出排版精美的回答。""")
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
        content="👋 **欢迎使用 Web Scraping Agent (Qwen-Max 版)**!\n\n我是一个具备强力穿透防爬机制的网页分析智能体。我可以为你抓取、提纯并总结任意网页内容。\n\n👉 *请发送一个网址开始测试。*"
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