import pandas as pd
def convert_excel_to_csv(excel_path, csv_path):
    """
    将Excel文件转换为CSV格式。

    参数:
    excel_path: str，Excel文件的路径。
    csv_path: str，输出CSV文件的路径。
    """
    try:
        # 读取Excel文件
        df = pd.read_excel(excel_path)

        # 将DataFrame保存到CSV文件
        df.to_csv(csv_path, index=False)  # index=False表示不保存行索引到CSV文件中

        print(f"文件已成功转换并保存到 {csv_path}")
    except Exception as e:
        print(f"转换过程中发生错误: {e}")


# 使用示例
excel_file_path = '0114.xlsx'  # 替换成你的Excel文件路径
csv_file_path = 'OSAdata1.csv'  # 替换成你想要保存CSV文件的路径

convert_excel_to_csv(excel_file_path, csv_file_path)