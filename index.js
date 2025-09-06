const express = require("express");
const dotenv = require("dotenv");
const { Pinecone } = require("@pinecone-database/pinecone");
const { GoogleGenerativeAI } = require("@google/generative-ai");

dotenv.config();
const app = express();
app.use(express.json());

// === INIT SERVICES ===

// Pinecone client
const pinecone = new Pinecone({
  apiKey: process.env.PINECONE_API_KEY,
});
const index = pinecone.Index(process.env.PINECONE_INDEX);

// Gemini client
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);

// Embedding model
const embedModel = genAI.getGenerativeModel({
  model: "text-embedding-004", // Gemini embedding model
});

// LLM model
const llmModel = genAI.getGenerativeModel({
  model: "gemini-1.5-flash",
});

/**
 * Generate embeddings with Gemini
 */
async function generateEmbedding(text) {
  const result = await embedModel.embedContent(text);
  return result.embedding.values; // float array
}

/**
 * Insert documents into Pinecone
 */
app.post("/upsert", async (req, res) => {
  const { documents } = req.body;

  try {
    const vectors = await Promise.all(
      documents.map(async (doc, i) => {
        const emb = await generateEmbedding(doc);
        return {
          id: `doc-${Date.now()}-${i}`,
          values: emb,
          metadata: { text: doc },
        };
      })
    );

    await index.upsert(vectors);
    res.json({ success: true, inserted: vectors.length });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Upsert failed" });
  }
});

/**
 * RAG Query
 */
app.post("/ask", async (req, res) => {
  const { query } = req.body;

  try {
    // 1. Embed query with Gemini
    const queryEmb = await generateEmbedding(query);

    // 2. Search Pinecone
    const results = await index.query({
      vector: queryEmb,
      topK: 3,
      includeMetadata: true,
    });

    const context = results.matches
      .map(match => match.metadata.text)
      .join("\n\n");

    // 3. Build Gemini prompt
    const prompt = `
You are an AI assistant. Use the following context to answer the question.

Context:
${context}

Question: ${query}
Answer:
    `;

    // 4. Ask Gemini LLM
    const result = await llmModel.generateContent(prompt);

    res.json({
      answer: result.response.text(),
      sources: results.matches.map(m => m.metadata),
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "RAG query failed" });
  }
});

app.listen(3000, () => {
  console.log("🚀 Gemini RAG API running at http://localhost:3000");
});
