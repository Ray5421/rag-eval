import pandas as pd
from typing import Optional


class Reporter:
    """结果输出类"""
    
    @staticmethod
    def print_summary(result, title: str = "评估结果"):
        """打印评估结果摘要"""
        print(f"\n=== {title} ===")
        print(result)
    
    @staticmethod
    def print_dataframe(result, title: str = "每条数据的评估结果"):
        """打印 DataFrame 格式的结果"""
        df = result.to_pandas()
        print(f"\n=== {title} ===")
        print(df.to_string())
    
    @staticmethod
    def to_csv(result, path: str, with_avg: bool = True):
        """保存为 CSV 文件"""
        df = result.to_pandas()
        
        if with_avg:
            avg_scores = {
                "user_input": "【平均分】",
                "response": "",
                "retrieved_contexts": "",
                "reference": "",
            }
            for metric_name in df.columns:
                if metric_name not in ["user_input", "response", "retrieved_contexts", "reference"]:
                    avg_scores[metric_name] = round(df[metric_name].mean(), 3)
            
            avg_row = pd.DataFrame([avg_scores])
            df = pd.concat([df, avg_row], ignore_index=True)
        
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"评估结果已保存到: {path}")
    
    @staticmethod
    def print_low_score_samples(result, metric: str = "faithfulness", threshold: float = 0.5):
        """打印低分样本"""
        df = result.to_pandas()
        low_samples = df[df[metric] < threshold]
        
        if len(low_samples) > 0:
            print(f"\n⚠️  发现 {len(low_samples)} 条低分样本（{metric} < {threshold}）：")
            for _, sample in low_samples.iterrows():
                print(f"\n问题：{sample['user_input']}")
                print(f"回答：{sample['response'][:100]}...")
                print(f"{metric}：{sample[metric]}")
        else:
            print(f"\n✓ 没有发现低分样本（{metric} < {threshold}）")
