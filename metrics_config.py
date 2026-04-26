from prometheus_client import Gauge, Counter, Histogram

# Объявляем всё здесь один раз
SYSTEM_RAM = Gauge('system_ram_usage_percent', 'System RAM Usage')
SYSTEM_CPU = Gauge('system_cpu_usage_percent', 'System CPU Usage')
ACTIVE_WORKERS = Gauge('active_workers_count', 'Number of active threads processing repos')
PROCESSED_REPOS = Counter('processed_repos_total', 'Total processed repositories')
ROS_ANALYSIS_TIME = Histogram('roslyn_analysis_seconds', 'Time spent on Roslyn static analysis')

# Твои новые метрики для анализа "узких мест"
INFERENCE_TIME = Histogram('inference_time_seconds', 'Total evaluate time')
BERT_INFERENCE_TIME = Histogram('bert_inference_seconds', 'Time spent on BERT')
CODE_SIZE_BYTES = Counter('processed_code_bytes_total', 'Processed bytes')