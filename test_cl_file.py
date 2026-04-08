# test_cl_file.py 单独新建这个文件
import chainlit as cl
import os

@cl.on_chat_start
async def start():
    # 用你已经生成的真实文件测试
    # 把下面路径换成你 output_data 里实际存在的任意一个 csv 文件
    real_path = r"C:\Users\24275\Desktop\langchain_ui\output_data\提取结果_1775530657_615766.csv"
    
    # 方案A：content= 传字节
    with open(real_path, "rb") as f:
        file_bytes = f.read()
    print(f"读取字节数: {len(file_bytes)}")
    
    try:
        elements_a = [cl.File(name="测试文件A.csv", content=file_bytes)]
        await cl.Message(content="方案A（content=字节）：", elements=elements_a).send()
        print("✅ 方案A成功")
    except Exception as e:
        print(f"❌ 方案A失败: {e}")

    # 方案B：path= 传绝对路径
    try:
        elements_b = [cl.File(name="测试文件B.csv", path=real_path, display="inline")]
        await cl.Message(content="方案B（path=绝对路径）：", elements=elements_b).send()
        print("✅ 方案B成功")
    except Exception as e:
        print(f"❌ 方案B失败: {e}")