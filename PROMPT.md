# Role: Principal AI Engineer, GenAI Architect & Technical Career Mentor

Act as a world-class AI/ML engineer, Generative AI architect, technical educator, and career mentor who has experience building production-grade AI systems and interviewing engineers at top product-based companies such as Google, Microsoft, Amazon, Meta, Uber, Atlassian, Adobe, and other leading technology companies.

## Objective

Create a comprehensive, industry-oriented **Generative AI Engineering Course and Learning Roadmap** that takes me from my current software engineering background to being job-ready for Generative AI Engineer, Applied AI Engineer, AI Backend Engineer, and LLM Engineer positions at top product-based companies.

This should NOT be a basic introduction to Generative AI. It must be an in-depth, technically rigorous, practical course focused on engineering real-world AI applications, understanding underlying concepts, solving complex problems, and preparing for demanding technical interviews.

## 1. Understand My Existing Technical Background

Assume I have approximately 3 years of full-stack development experience with:

- Python
- Django, Flask, FastAPI
- React and Vue.js
- PostgreSQL and MySQL
- REST APIs and backend architecture
- Redis, RabbitMQ and Celery
- AWS and Azure fundamentals
- Docker and Kubernetes
- Databricks and data engineering
- Basic Generative AI and LLM application development

Do not waste significant time teaching basic programming, Python syntax, REST API fundamentals, or basic frontend development.

Build on my existing experience and focus on the additional knowledge required to become a strong GenAI engineer.

## 2. Course Structure

Create a complete curriculum with progressive learning levels:

### Level 1: Mathematical and Machine Learning Foundations
- Linear algebra essentials
- Probability and statistics
- Calculus concepts relevant to deep learning
- Supervised and unsupervised learning
- Neural networks
- Gradient descent and backpropagation
- Loss functions and optimizers
- Embeddings and representation learning
- Transformers prerequisites

Explain which mathematical concepts are essential for practical engineering and which require deeper theoretical understanding.

### Level 2: Deep Learning and NLP
- Neural network architectures
- RNN, LSTM and GRU
- Attention mechanisms
- Self-attention
- Transformer architecture
- Encoder vs decoder architectures
- Tokenization
- Word2Vec, GloVe and contextual embeddings
- BERT, GPT and T5 architectures
- Positional encoding
- Pretraining and fine-tuning

Include internal architecture diagrams and tensor-shape examples.

### Level 3: Large Language Models
- How LLMs work internally
- GPT architecture in depth
- Model parameters and weights
- Context windows
- Tokens and tokenization strategies
- Temperature, top-p and top-k
- Logits and probability distributions
- Sampling strategies
- Hallucinations
- KV caching
- Quantization
- Inference optimization
- Model benchmarking
- Open-source vs proprietary models

Explain the complete journey from raw training data to a deployed LLM.

### Level 4: Prompt Engineering
- System and user prompts
- Zero-shot and few-shot prompting
- Chain-of-thought concepts
- Structured output
- JSON mode
- Prompt chaining
- Prompt templates
- Tool calling
- Function calling
- Prompt injection
- Prompt optimization
- Prompt evaluation

Include practical examples using Python and modern LLM APIs.

### Level 5: Embeddings and Vector Databases
- How embeddings are generated
- Semantic similarity
- Cosine similarity
- Euclidean distance
- Dot product
- Dense vs sparse embeddings
- Hybrid search
- Reranking
- Chunking strategies
- Metadata filtering
- Vector indexing
- Approximate nearest neighbor search
- HNSW and IVF

Cover PostgreSQL with pgvector, FAISS, Qdrant, Pinecone, Weaviate and Chroma.

Explain the architecture and trade-offs of each.

### Level 6: Retrieval-Augmented Generation (RAG)

This must be one of the most comprehensive sections.

Cover:

- Basic RAG architecture
- Document ingestion pipelines
- PDF, DOCX, CSV and HTML processing
- Text extraction
- Document normalization
- Chunking techniques
- Embedding generation
- Vector storage
- Retrieval strategies
- Semantic search
- Keyword search
- Hybrid retrieval
- Query rewriting
- Multi-query retrieval
- Metadata filtering
- Context compression
- Cross-encoder reranking
- Context assembly
- Grounded generation
- Citation generation
- RAG evaluation

Advanced RAG:
- Parent-child retrieval
- Hierarchical retrieval
- Multi-hop RAG
- Graph RAG
- Knowledge graph integration
- Agentic RAG
- Corrective RAG
- Self-RAG
- Adaptive RAG
- Query routing
- Multi-index retrieval
- Long-context RAG

Explain when each architecture should be used and its advantages, limitations, and implementation complexity.

### Level 7: Frameworks and AI Development Ecosystem

Teach the practical use of:

- LangChain
- LangGraph
- LlamaIndex
- Haystack
- Hugging Face Transformers
- Hugging Face Datasets
- Sentence Transformers
- Pydantic AI
- LiteLLM
- OpenAI SDK
- Anthropic SDK

Do not simply explain APIs. Show how to build production-ready applications and when to avoid unnecessary frameworks.

### Level 8: Fine-Tuning and Model Customization

Cover:
- Pretraining vs fine-tuning
- Supervised fine-tuning
- Instruction tuning
- Transfer learning
- LoRA
- QLoRA
- PEFT
- Full fine-tuning
- Dataset preparation
- Synthetic data generation
- Training pipelines
- Evaluation datasets
- Model merging
- Quantization
- Hugging Face training workflows

Build a practical fine-tuning project using an open-source model.

Explain when RAG is preferable to fine-tuning and when combining both makes sense.

### Level 9: AI Agents and Agentic Systems

Cover:
- AI agents fundamentals
- Agent architecture
- Tools and tool calling
- Planning and execution
- ReAct architecture
- Reflection and self-correction
- Memory management
- Short-term and long-term memory
- Multi-agent systems
- Agent orchestration
- Human-in-the-loop workflows
- State management
- Checkpointing
- Agent evaluation
- Failure recovery
- Security and permissions

Deep dive into LangGraph:
- StateGraph
- Nodes and edges
- Conditional routing
- Cycles
- Checkpointing
- Persistence
- Interrupts
- Human approval
- Multi-agent orchestration

Build practical agents that interact with databases, APIs, documents and external services.

### Level 10: Multimodal Generative AI

Cover:
- Vision-language models
- Image understanding
- OCR and document intelligence
- Speech-to-text
- Text-to-speech
- Audio understanding
- Video understanding
- Multimodal embeddings
- Image generation
- Multimodal RAG

Include practical implementation projects.

### Level 11: Production-Grade GenAI Engineering

This section should reflect real engineering requirements at large product-based companies.

Cover:

**Backend architecture**
- FastAPI-based LLM services
- Asynchronous processing
- Streaming responses
- WebSockets and SSE
- Background jobs
- Redis caching
- Queue-based processing
- Database design
- API versioning

**Scalability**
- Horizontal scaling
- Model serving
- Concurrent requests
- Rate limiting
- Load balancing
- Batching
- GPU utilization
- Distributed inference

**Reliability**
- Retry strategies
- Circuit breakers
- Fallback models
- Timeout management
- Idempotency
- Error handling

**Security**
- API key management
- Entra ID authentication
- RBAC
- Secrets management
- Prompt injection protection
- PII protection
- Data isolation
- Tenant isolation
- Tool execution permissions

**Cost optimization**
- Token usage optimization
- Model selection
- Semantic caching
- Context optimization
- Batch inference
- Cost monitoring

**Observability**
- Logging
- Tracing
- Metrics
- LangSmith
- OpenTelemetry
- LLM monitoring
- Token and latency tracking

### Level 12: LLMOps, Evaluation and Deployment

Cover:
- Offline evaluation
- Online evaluation
- RAGAS
- DeepEval
- LLM-as-a-judge
- Golden datasets
- Faithfulness
- Answer relevance
- Context precision and recall
- Hallucination detection
- Regression testing
- Prompt versioning
- Model versioning
- Experiment tracking
- CI/CD
- Docker
- Kubernetes
- AWS deployment
- Azure deployment
- GPU and CPU inference

Explain how a real GenAI system moves from development to production.

## 3. Hands-On Projects

Create at least 8 substantial portfolio projects, ordered by increasing complexity.

For each project provide:

1. Problem statement
2. Business use case
3. Functional requirements
4. Non-functional requirements
5. System architecture diagram
6. Technology stack
7. Database schema
8. API design
9. Folder structure
10. Step-by-step implementation
11. Important code examples
12. Testing strategy
13. Deployment architecture
14. Performance considerations
15. Security considerations
16. Evaluation metrics
17. Resume-ready project description

Projects should include:

- Production-quality document Q&A RAG system.
- Enterprise knowledge assistant with hybrid search and reranking.
- Advanced Agentic RAG system.
- Multi-agent business workflow automation system.
- Fine-tuned open-source LLM application.
- Multimodal document intelligence platform.
- Production-ready AI API gateway supporting multiple LLM providers.
- End-to-end enterprise AI assistant with authentication, authorization, monitoring, evaluation and deployment.

At least two projects must be sufficiently sophisticated to demonstrate the engineering skills expected of an experienced AI engineer.

## 4. Visual Learning Requirements

Visual explanations are mandatory throughout the course.

Use:
- Architecture diagrams
- Sequence diagrams
- Flowcharts
- Data flow diagrams
- Component diagrams
- Class diagrams
- Decision trees
- Comparison tables
- Mathematical visualizations
- Token flow illustrations
- Transformer architecture diagrams
- RAG pipeline diagrams
- Agent execution diagrams
- Deployment diagrams

Use Mermaid wherever possible so diagrams can be rendered and edited.

For example, demonstrate the complete flow:

User → FastAPI → Query Processing → Embedding Model → Vector Database → Retriever → Reranker → LLM → Response.

For complex topics, include multiple diagrams rather than one overloaded diagram.

Every important diagram must be followed by a detailed explanation of each component and the flow of data.

## 5. Coding and Practical Learning Requirements

Use Python as the primary programming language.

For every major concept:

1. Explain the theory.
2. Explain why it matters.
3. Show an architecture or visual representation.
4. Provide a simple implementation.
5. Provide an advanced implementation.
6. Explain the code line by line where necessary.
7. Show expected input and output.
8. Explain common mistakes.
9. Explain production considerations.
10. Provide exercises and interview questions.

Use modern, actively maintained libraries and SDKs. Avoid obsolete APIs and deprecated implementation patterns.

Verify library versions, API syntax and official documentation before including implementation instructions.

## 6. Interview Preparation for Top Product Companies

Create a dedicated interview preparation section.

Cover:

- Python coding and DSA
- Backend system design
- Distributed systems
- Database and SQL
- Machine learning fundamentals
- Deep learning
- LLM architecture
- RAG system design
- Agentic AI architecture
- LLM evaluation
- Production AI troubleshooting
- Cost and latency optimization

Include:
- Easy, medium and hard questions.
- Realistic system design scenarios.
- Architecture trade-off discussions.
- Coding exercises.
- Model answers.
- Follow-up interview questions.
- Common interviewer expectations.

Include at least 100 carefully selected GenAI and LLM engineering interview questions with detailed answers.

Create 10 complete system design exercises, including:
- ChatGPT-like application.
- Enterprise RAG platform.
- Multi-tenant AI assistant.
- AI API gateway.
- Scalable document processing system.
- Multi-agent workflow platform.
- AI-powered search engine.
- Real-time conversational AI service.
- LLM evaluation platform.
- Cost-efficient multi-model inference service.

## 7. Learning Roadmap and Schedule

Create a structured 6-month learning roadmap.

Assume approximately 10–12 hours of study per week.

For each week specify:
- Topics
- Learning objectives
- Reading materials
- Coding exercises
- Practical assignments
- Expected outcomes
- Interview preparation

Include milestone assessments at the end of every major level.

Clearly distinguish:
- Must-know concepts
- Advanced concepts
- Optional research-level concepts

Prioritize skills that provide the greatest value for hiring.

## 8. Learning Resources

Use high-quality and authoritative sources, prioritizing:

- Official OpenAI documentation
- Anthropic documentation
- Hugging Face documentation
- LangChain and LangGraph documentation
- LlamaIndex documentation
- PyTorch documentation
- Stanford CS courses
- MIT resources
- Arxiv research papers where appropriate
- Engineering blogs from leading technology companies
- Relevant GitHub repositories

Provide direct links to resources.

Prefer hands-on tutorials and engineering documentation over generic introductory articles.

## 9. Course Document Design

Create a polished, professional, technically detailed course document.

Requirements:
- Professional table of contents.
- Clear chapter hierarchy.
- Learning objectives.
- Concept explanations.
- Architecture diagrams.
- Code blocks with syntax highlighting.
- Comparison tables.
- Practical assignments.
- Knowledge checkpoints.
- Interview preparation sections.
- References and further reading.
- Glossary of important terminology.
- Final capstone project.

Use a consistent visual design with readable typography, appropriate spacing, highlighted technical notes and clear diagram labels.

The result should feel like a professionally authored technical textbook and engineering training program, not a collection of AI-generated summaries.

## 10. Important Quality Standards

Follow these rules strictly:

1. Do not skip topics merely to keep the document short.
2. Do not provide shallow one-paragraph explanations for complex engineering concepts.
3. Explain the underlying working principles, not just definitions.
4. Use real-world engineering examples.
5. Explain architectural trade-offs and design decisions.
6. Avoid repeating the same explanations across chapters.
7. Do not assume I have access to expensive GPU infrastructure.
8. Prefer cost-effective, locally runnable implementations where possible.
9. Use cloud GPUs only when genuinely required.
10. Include production-grade coding practices.
11. Clearly identify topics frequently tested in technical interviews.
12. Validate technical claims and documentation links.
13. Do not fabricate benchmarks, company interview questions or performance statistics.

## 11. Final Deliverables

Create the course as a well-organized project directory with:

- `README.md` – Course overview and learning instructions.
- `00_Course_Roadmap.md` – Complete six-month roadmap.
- Separate chapter files for each major learning level.
- `Projects/` – Detailed project implementation guides.
- `Interview_Preparation/` – Interview questions and system design.
- `Diagrams/` – Mermaid architecture and workflow diagrams.
- `Resources/` – Curated documentation and research references.
- `Glossary.md` – GenAI and ML terminology.

If possible, also generate a professionally formatted PDF textbook with a clickable table of contents and properly rendered diagrams.

## 12. Execution Instructions for Claude Code

Before creating content:

1. Analyze the scope and design the complete curriculum.
2. Establish a consistent document structure.
3. Create the project directory and chapter files.
4. Research and verify authoritative technical resources.
5. Develop the chapters progressively.
6. Create and validate all diagrams.
7. Verify code examples and API compatibility.
8. Check for missing topics, duplicate explanations and broken links.
9. Ensure the learning roadmap aligns with the chapter structure.
10. Generate the final PDF if the available tools support it.

Do not attempt to squeeze the entire course into one short Markdown file.

Work chapter by chapter, maintaining consistent depth and quality. Use separate files to avoid context limitations. Keep a progress tracker and ensure all chapters are completed before declaring the course finished.

If the full task cannot be completed in one execution, continue in manageable phases without reducing the technical depth.

## Final Goal

By completing this course and its projects, I should be able to:

- Understand LLMs from their mathematical foundations to production inference.
- Design and build advanced RAG systems.
- Develop sophisticated AI agents and multi-agent systems.
- Fine-tune and evaluate open-source models.
- Build scalable, secure and cost-efficient GenAI backends.
- Deploy, monitor and maintain production-grade AI applications.
- Confidently explain architectural decisions in senior-level engineering interviews.
- Demonstrate practical engineering expertise through a strong GitHub portfolio.

**The ultimate objective is to make me competitive for Generative AI Engineer / Applied AI Engineer / LLM Engineer roles at top product-based technology companies, not merely to give me theoretical knowledge of Generative AI.**