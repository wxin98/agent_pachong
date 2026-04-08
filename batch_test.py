"""
高并发爬虫引擎 —— 批量存活测试工具
功能：读取本地 txt 网址列表，并发测试 Crawl4AI 和 Scrapling 的连通性，生成测试报告。
"""

import asyncio
import csv
import time
import os

# 从你的主程序中直接导入写好的两个顶级爬虫工具
# ⚠️ 注意：如果你的主文件不叫 app.py，请把下面的 'app' 改成你的文件名（不要带.py）
from app_pdfexcel8 import scrape_with_crawl4ai, scrape_with_scrapling

# 设置并发信号量（限制同时打开的浏览器数量，防止电脑内存撑爆）
# 如果你的电脑配置好，可以改成 10；普通电脑建议 5
CONCURRENCY_LIMIT = 5
sem = asyncio.Semaphore(CONCURRENCY_LIMIT)

async def test_single_url(url: str, index: int, total: int):
    """测试单个网址的连通性"""
    url = url.strip()
    if not url:
        return None
        
    async with sem:
        print(f"⏳ [{index}/{total}] 开始测试: {url}")
        start_time = time.time()
        
        try:
            # 1. 优先测试主引擎 Crawl4AI
            res_crawl = await scrape_with_crawl4ai.ainvoke({"url": url})
            cost_time = round(time.time() - start_time, 2)
            
            # 🌟 修复点：只要返回的文本里明确包含 "Crawl4AI 失败" 或 "报错"，就判定为抓取失败！
            if "Crawl4AI 失败" not in res_crawl and "报错" not in res_crawl:
                print(f"✅ [{index}/{total}] Crawl4AI 成功! ({cost_time}s) -> {url}")
                return {"url": url, "status": "✅ 成功 (Crawl4AI)", "length": len(res_crawl), "time": cost_time, "error": ""}
            
            # 2. 如果 Crawl4AI 失败，触发备用引擎 Scrapling 测试
            print(f"⚠️ [{index}/{total}] Crawl4AI 失败，触发 Scrapling 降级测试...")
            start_time_scrap = time.time()
            res_scrap = await scrape_with_scrapling.ainvoke({"url": url})
            cost_time_scrap = round(time.time() - start_time_scrap, 2)
            
            # Scrapling 的失败提示里包含 "彻底失败"
            if "彻底失败" not in res_scrap:
                print(f"🆗 [{index}/{total}] Scrapling 救场成功! ({cost_time_scrap}s) -> {url}")
                return {"url": url, "status": "🆗 成功 (Scrapling降级)", "length": len(res_scrap), "time": cost_time_scrap, "error": ""}
            else:
                # 双引擎全部阵亡
                print(f"❌ [{index}/{total}] 双引擎全灭! -> {url}")
                return {"url": url, "status": "❌ 彻底失败", "length": 0, "time": cost_time + cost_time_scrap, "error": res_scrap[:100]}
                
        except Exception as e:
            print(f"💥[{index}/{total}] 代码异常崩溃: {str(e)}")
            return {"url": url, "status": "💥 异常崩溃", "length": 0, "time": 0, "error": str(e)}

async def main():
    file_name = "url.txt"  # 👈 这里改成你实际的文件名，例如 "信息源内网址.txt"
    
    if not os.path.exists(file_name):
        print(f"❌ 找不到文件: {file_name}，请确保它在当前目录下。")
        return
        
    with open(file_name, "r", encoding="utf-8") as f:
        urls =[line.strip() for line in f if line.strip()]
        
    total_urls = len(urls)
    print(f"🚀 读取到 {total_urls} 个网址，准备开启高并发测试 (并发数: {CONCURRENCY_LIMIT})...")
    
    # 构建所有的并发任务
    tasks =[test_single_url(url, i+1, total_urls) for i, url in enumerate(urls)]
    
    # asyncio.gather 会让这批任务同时去执行！
    results = await asyncio.gather(*tasks)
    
    # 过滤掉空行导致的结果
    valid_results = [r for r in results if r is not None]
    
    # ==========================================
    # 生成测试报告 (CSV 格式，Excel 可打开)
    # ==========================================
    report_name = f"爬虫连通性测试报告_{int(time.time())}.csv"
    headers = ["url", "status", "length", "time", "error"]
    
    with open(report_name, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(valid_results)
        
    success_count = sum(1 for r in valid_results if "成功" in r["status"])
    print(f"\n🎉 批量测试完成！")
    print(f"📊 总计: {total_urls} | 成功: {success_count} | 失败: {total_urls - success_count}")
    print(f"💾 详细报告已保存至: {report_name}，请使用 Excel 打开查看！")

if __name__ == "__main__":
    asyncio.run(main())