const express = require("express");
const dotenv = require("dotenv");
const multer = require("multer");
const pdfParse = require("pdf-parse");
const xlsx = require("xlsx");
const fs = require("fs");
const axios = require("axios");
const math = require("mathjs");
const cors = require("cors");

const { Pinecone } = require("@pinecone-database/pinecone");
const { GoogleGenerativeAI } = require("@google/generative-ai");

dotenv.config();
const app = express();
app.use(express.json());
app.use(cors());

// ====================== Pinecone + Gemini Setup ======================
const pinecone = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
const index = pinecone.Index(process.env.PINECONE_INDEX);

const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);
const embedModel = genAI.getGenerativeModel({ model: "text-embedding-004" });
const llmModel = genAI.getGenerativeModel({ model: "gemini-1.5-flash" });

// ====================== In-memory chat memory ======================
let chatHistory = []; // For multi-turn conversation

// ====================== File Upload ======================
const upload = multer({ dest: "uploads/" });

// Generate embeddings
async function generateEmbedding(text) {
  const result = await embedModel.embedContent(text);
  return result.embedding.values;
}

// Safe JSON parser for LLM outputs
function parseJSON(text) {
  try {
    const cleaned = text.replace(/```json/g, "").replace(/```/g, "").trim();
    return JSON.parse(cleaned);
  } catch (err) {
    console.error("JSON parse error:", err, "Text:", text);
    return null;
  }
}

// ====================== Upload Endpoint ======================
app.post("/upload", upload.single("file"), async (req, res) => {
  try {
    const filePath = req.file.path;
    const ext = req.file.originalname.split(".").pop().toLowerCase();

    let textContent = "";

    if (ext === "pdf") {
      const dataBuffer = fs.readFileSync(filePath);
      const pdfData = await pdfParse(dataBuffer);
      textContent = pdfData.text;
    } else if (ext === "xlsx" || ext === "xls") {
      const workbook = xlsx.readFile(filePath);
      const sheetName = workbook.SheetNames[0];
      const sheet = xlsx.utils.sheet_to_csv(workbook.Sheets[sheetName]);
      textContent = sheet;
    } else {
      return res.status(400).json({ error: "Only PDF or Excel files allowed" });
    }

    const chunks = textContent.match(/(.|[\r\n]){1,500}/g);

    let vectors = [];
    for (let i = 0; i < chunks.length; i++) {
      const embedding = await generateEmbedding(chunks[i]);
      vectors.push({
        id: `${req.file.originalname}-${i}`,
        values: embedding,
        metadata: { text: chunks[i] },
      });
    }

    await index.upsert(vectors);
    fs.unlinkSync(filePath);

    res.json({ message: "File processed & upserted into Pinecone", chunks: chunks.length });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "File processing failed" });
  }
});

// ====================== Tool 1: Pinecone RAG ======================
async function ragAnswer(query) {
  const queryEmbedding = await generateEmbedding(query);
  const search = await index.query({
    vector: queryEmbedding,
    topK: 5,
    includeMetadata: true,
  });

  const context = search.matches.map((m) => m.metadata.text).join("\n\n");

  const llmResponse = await llmModel.generateContent(
    `Use the following context to answer:\n\n${context}\n\nQuestion: ${query}`
  );

  return llmResponse.response.text();
}

// ====================== Tool 2: Web Search (Tavily) ======================
async function webSearchAnswer(query) {
  try {
    const res = await axios.post("https://api.tavily.com/search", {
      api_key: process.env.TAVILY_API_KEY,
      query,
      max_results: 3,
    });
    const results = res.data.results.map((r) => `- ${r.title}: ${r.url}`).join("\n");
    return `Here are some web search results:\n${results}`;
  } catch (err) {
    return "Web search failed.";
  }
}

// ====================== Tool 3: Math ======================
async function mathAnswer(query) {
  try {
    // Convert natural language to math expression using Gemini
    const llmResponse = await llmModel.generateContent(`
      Convert the following natural language into a valid mathematical expression only:
      "${query}"
    `);

    const expression = llmResponse.response.text().trim();
    const result = math.evaluate(expression);
    return `The result of ${expression} is ${result}`;
  } catch (err) {
    return `I couldn't calculate: ${query}`;
  }
}

// ====================== Agent Endpoint ======================
app.post("/agent", async (req, res) => {
  try {
    const { query } = req.body;

    // Append user message to memory
    chatHistory.push({ role: "user", content: query });

    // Include memory in prompt
    const context = chatHistory.map(h => `${h.role}: ${h.content}`).join("\n");

    // Ask Gemini to select tool
    const planResponse = await llmModel.generateContent(`
      You are an AI agent with memory. Use past conversation to decide which tool to use:
      - "pinecone" → uploaded documents
      - "web" → internet info
      - "math" → calculations
      Respond ONLY in JSON:
      {"tool": "pinecone" | "web" | "math", "reason": "..."}
      Conversation so far:
      ${context}
      Query: ${query}
    `);

    const toolChoice = parseJSON(planResponse.response.text());
        console.log("toolChoice",toolChoice)
    let answer;
    if (toolChoice?.tool === "pinecone") {
      answer = await ragAnswer(query);
    } else if (toolChoice?.tool === "web") {
      answer = await webSearchAnswer(query);
    } else if (toolChoice?.tool === "math") {
      answer = await mathAnswer(query);
    } else {
      answer = "I couldn't decide which tool to use.";
    }

    // Append agent response to memory
    chatHistory.push({ role: "agent", content: answer });

    res.json({ query, tool: toolChoice?.tool, reason: toolChoice?.reason, answer });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Agent failed" });
  }
});

// ====================== Start Server ======================
app.listen(3000, () => console.log("🚀 Agentic RAG running at http://localhost:3000"));
