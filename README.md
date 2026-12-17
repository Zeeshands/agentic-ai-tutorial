# 🤖 Agentic AI Tutorial with OpenAI

A hands-on tutorial for learning agentic AI patterns using **OpenAI models**. Build intelligent agents that can reason, retrieve information, use tools, and orchestrate complex workflows.

## 🎯 What You'll Learn

This tutorial teaches you four fundamental patterns in agentic AI:

1. **🧠 ReAct (Reasoning + Acting)** - How agents think step-by-step to solve problems
2. **📚 RAG (Retrieval Augmented Generation)** - How to ground AI responses in real data
3. **🛠️ Tool Use (MCP-style)** - How agents interact with external systems
4. **🔄 Workflow Orchestration** - How to combine everything into complex behaviors

## 📋 Prerequisites

- **Python 3.9+** 
- **OpenAI API key**
- API credits for the models you select
- Internet access
- **macOS, Linux, or Windows** (with WSL2)

## 🚀 Quick Start (5 minutes)

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/agentic-ai-tutorial.git
cd agentic-ai-tutorial
```

### Step 2: Create Virtual Environment

```bash
python3 -m venv ai-agents-env
source ai-agents-env/bin/activate  # On Windows: ai-agents-env\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Configure OpenAI

Create or update `.env`:

```bash
OPENAI_API_KEY=your_api_key_here
REASONING_MODEL=gpt-4o-mini
ANALYSIS_MODEL=gpt-4o-mini
CODING_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
```

### Step 5: Test Your Setup

```bash
python test_openai.py
```

You should see:
```
✅ OpenAI chat test passed
✅ OpenAI embedding test passed
✅ All tests passed!
```

### Step 7: Run the Application

```bash
python run.py
```

Open your browser to: **http://localhost:8501**

## 📈 AI Observability with Prometheus

The app exposes Prometheus metrics at `http://127.0.0.1:8000/metrics` while it
is running. The endpoint binds to localhost by default; run Prometheus on the
same host or use a secured tunnel/reverse proxy when scraping remotely.

Add the following scrape job to `prometheus.yml`:

```yaml
scrape_configs:
  - job_name: agentic-ai
    static_configs:
      - targets: ["127.0.0.1:8000"]
```

Set `PROMETHEUS_METRICS_PORT` to change the metrics port. The application exports:

- `ai_requests_total`: total chat and embedding requests, labeled by component, model, and operation.
- `ai_request_duration_seconds`: request latency histogram for chat and embeddings.
- `ai_request_errors_total`: failed requests, labeled by component, model, and operation.
- `ai_input_tokens_total`: input tokens; provider-reported for chat, tokenizer-estimated for embeddings.
- `ai_output_tokens_total`: provider-reported generated tokens for chat requests.
- `ai_active_requests`: current in-flight requests, labeled by component, model, and operation.
- `ai_estimated_cost_usd_total`: estimated cumulative cost by component and model.

Cost defaults assume `gpt-4o-mini` rates ($0.15/1M input tokens, $0.60/1M output tokens) and `text-embedding-3-small` rates ($0.02/1M input tokens). Override these when using different models:

```bash
AI_INPUT_COST_PER_1M_TOKENS_USD=0.15
AI_OUTPUT_COST_PER_1M_TOKENS_USD=0.60
AI_EMBEDDING_COST_PER_1M_TOKENS_USD=0.02
```

Example Grafana/Prometheus queries:

```promql
sum by (model, operation) (rate(ai_requests_total[5m]))
histogram_quantile(0.95, sum by (le, component) (rate(ai_request_duration_seconds_bucket[5m])))
sum by (component, model, operation) (rate(ai_request_errors_total[5m]))
sum by (model) (rate(ai_input_tokens_total[5m]))
sum by (model) (rate(ai_output_tokens_total[5m]))
sum by (component, model, operation) (ai_active_requests)
sum by (model) (rate(ai_estimated_cost_usd_total[1h])) * 3600
```

## 📁 Project Structure

```
agentic-ai-tutorial/
├── src/
│   ├── config.py           # OpenAI configuration
│   ├── react_agent.py      # ReAct reasoning implementation
│   ├── rag_engine.py       # RAG system with vector storage
│   ├── tool_system.py      # Tool framework (MCP-style)
│   ├── workflow.py         # LangGraph workflow orchestration
│   ├── main.py            # Streamlit web interface
│   └── cli.py             # Command-line interface
├── data/                  # Data storage
│   ├── vector_store/      # FAISS vector database
│   └── traces/           # Execution traces (for debugging)
├── requirements.txt      # Python dependencies
├── run.py               # Application launcher
├── test_openai.py       # OpenAI integration test
└── README.md           # This file
```

## 🎓 Tutorial Walkthrough

### Part 1: ReAct Pattern (Reasoning + Acting)

The ReAct pattern teaches agents to think before they act.

**Try it:**
1. Go to the **ReAct tab** in the web app
2. Ask: "What is Apple's P/E ratio and is it overvalued?"
3. Watch the reasoning steps unfold

**What's happening:**
```python
# The agent follows this loop:
Thought → Action → Observation → Thought → ...
```

**Key concepts:**
- **Thought**: Agent reasons about what to do next
- **Action**: Agent selects and executes a tool
- **Observation**: Agent sees the result
- **Iteration**: Process repeats until answer found

**Code to explore:** `src/react_agent.py`

### Part 2: RAG (Retrieval Augmented Generation)

RAG prevents hallucination by grounding responses in real documents.

**Try it:**
1. Go to the **RAG tab**
2. Click "Load Financial Documents" 
3. Ask: "What are the key risks?"
4. See retrieved documents and generated answer

**What's happening:**
```python
# RAG Pipeline:
Documents → Chunk → Embed → Store → Retrieve → Generate
```

**Key concepts:**
- **Chunking**: Split documents into manageable pieces
- **Embedding**: Convert text to vectors
- **Vector Store**: FAISS database for similarity search
- **Retrieval**: Find relevant chunks for a query
- **Generation**: Create answer using retrieved context

**Code to explore:** `src/rag_engine.py`

### Part 3: Tool System (MCP-style)

Tools extend what agents can do - like APIs for AI.

**Try it:**
1. Go to the **Tools tab**
2. Select `stock_data` tool
3. Enter ticker: `AAPL`
4. Click "Execute Tool"

**Available tools:**
- **stock_data**: Fetch real market data
- **calculator**: Perform calculations
- **web_search**: Search for information (mock)

**Key concepts:**
- **Tool Schema**: Define inputs/outputs
- **Validation**: Check parameters
- **Error Handling**: Graceful failures
- **Execution History**: Track tool use

**Code to explore:** `src/tool_system.py`

### Part 4: Complete Workflow

Combines all patterns into a comprehensive analysis system.

**Try it:**
1. Go to the **Workflow tab**
2. Enter ticker: `MSFT`
3. Click "Run Complete Analysis"
4. Explore all 5 result tabs

**What you'll see:**
- **Report**: Executive summary
- **Reasoning**: Step-by-step thought process
- **RAG Context**: Retrieved documents
- **Technical**: Market indicators
- **Sentiment**: Social media analysis

**Code to explore:** `src/workflow.py`

## 🛠️ Configuration

### Environment Variables

Create a `.env` file (optional):
```bash
# OpenAI settings
OPENAI_API_KEY=your_api_key_here
# OPENAI_BASE_URL=https://api.openai.com/v1

# Model selection
REASONING_MODEL=gpt-4o-mini
ANALYSIS_MODEL=gpt-4o-mini
CODING_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small

# Settings
LOG_LEVEL=INFO
VECTOR_STORE_TYPE=faiss
```

### Using Different Models

You can experiment with different models:

```bash
# Faster and lower-cost
REASONING_MODEL=gpt-4o-mini

# Higher-capability
REASONING_MODEL=gpt-4o
```

## 🔍 CLI Usage

The command-line interface is great for learning and debugging:

### Test Individual Components

```bash
# Test ReAct reasoning
python src/cli.py react "What is 2+2 and why?"

# Test RAG system
python src/cli.py rag AAPL "What are the risks?"

# Test tool execution
python src/cli.py tool stock_data --params '{"ticker": "GOOGL"}'

# Run complete workflow
python src/cli.py workflow NVDA --query "Should I invest?"
```

### Check System Status

```bash
# List available models
python src/cli.py models

# Verify setup
python src/cli.py check
```

## 🐛 Troubleshooting

### Common Issues and Solutions

| Problem | Solution |
|---------|----------|
| "OPENAI_API_KEY is not set" | Add `OPENAI_API_KEY` to `.env` or your shell environment |
| "Model not found" | Confirm the configured model is available to your OpenAI account |
| Authentication error | Check the API key and account permissions |
| Import errors | Check virtual environment is activated |
| Port 8501 in use | Run `streamlit run src/main.py --server.port 8502` |

### Debug Mode

Enable verbose logging:
```python
# In src/config.py
verbose: bool = True  # Set to True for debug output
```

Check console output while running for detailed logs.

## 📚 Understanding the Code

### Key Design Patterns

1. **State Management** - How data flows through the system
2. **Prompt Engineering** - Crafting effective LLM instructions  
3. **Error Recovery** - Graceful handling of failures
4. **Caching** - Preserving results across interactions
5. **Modular Design** - Each component works independently

### Learning Path

**Beginner:**
1. Run the web app and try each tab
2. Read the code comments in `src/react_agent.py`
3. Modify a prompt and see what changes

**Intermediate:**
1. Add a new tool in `src/tool_system.py`
2. Create custom documents for RAG
3. Modify the workflow to add a new step

**Advanced:**
1. Implement a new reasoning strategy
2. Add a different vector store
3. Create a production deployment

## 🎯 Educational Exercises

### Exercise 1: Add a New Tool
Create a weather tool that returns mock weather data.

**Hints:**
- Look at `StockDataTool` in `src/tool_system.py`
- Define schema with city parameter
- Return temperature and conditions

### Exercise 2: Improve RAG
Add PDF document loading to the RAG system.

**Hints:**
- Use `pypdf` library (already installed)
- Add method to `RAGEngine` class
- Handle text extraction and chunking

### Exercise 3: Custom Workflow
Create a news analysis workflow.

**Hints:**
- Combine sentiment analysis with RAG
- Add news-specific tools
- Generate summary report

## 📊 Performance Tips

- **Model Selection**: Start with smaller models for testing
- **Caching**: Results are cached in session state
- **Batch Processing**: Process multiple documents at once

## 🤝 Contributing

This is an educational project! Contributions welcome:

- Add new examples
- Improve documentation
- Fix bugs
- Add new features

## 📖 Resources

### Documentation
- [OpenAI Platform Docs](https://platform.openai.com/docs)
- [LangChain Docs](https://python.langchain.com/)
- [LangGraph Guide](https://langchain-ai.github.io/langgraph/)
- [Streamlit Docs](https://docs.streamlit.io/)

### Key Papers
- [ReAct: Reasoning and Acting](https://arxiv.org/abs/2210.03629)
- [RAG: Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401)
- [Toolformer](https://arxiv.org/abs/2302.04761)

### Videos & Tutorials
- [Building Agents with LangGraph](https://www.youtube.com/watch?v=example)
- [OpenAI API Tutorials](https://platform.openai.com/docs/overview)

## 📄 License

MIT License - Use freely for learning!

## 🙏 Acknowledgments

- **OpenAI** for the hosted model APIs
- **LangChain** for the excellent framework
- **Meta, Mistral, Qwen** teams for open-source models
- The open-source AI community

---

**Made for Learning** 🎓 | **100% Local** 🏠 | **No API Keys** 🔐 | **Open Source** 📖

## Support

If you found this tutorial helpful, please ⭐ star the repository!

Questions? Open an issue on GitHub.

Happy Learning! 🚀