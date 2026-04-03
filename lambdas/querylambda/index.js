const { BedrockRuntimeClient, InvokeModelCommand } = require("@aws-sdk/client-bedrock-runtime");
const { Client } = require("@opensearch-project/opensearch");
const aws4 = require("aws4");

// 🔹 CONFIG
const REGION = "ap-south-1";
const OPENSEARCH_ENDPOINT = "https://9cg1ns49865y38x4wn1c.ap-south-1.aoss.amazonaws.com"; // 🔴 replace
const INDEX_NAME = "bedrock-knowledge-base-default-index"; // 🔴 replace

const bedrock = new BedrockRuntimeClient({ region: REGION });

// 🔹 OpenSearch client with IAM auth
const client = new Client({
    node: OPENSEARCH_ENDPOINT,
    Connection: class {
        buildRequestObject(params) {
            const request = aws4.sign({
                service: "aoss",
                region: REGION,
                method: params.method,
                path: params.path,
                headers: params.headers,
                body: params.body,
                host: params.hostname
            });
            return request;
        }
    }
});

exports.handler = async (event) => {
    try {
        const body = JSON.parse(event.body || "{}");
        const query = body.query;

        if (!query) {
            return { statusCode: 400, body: "Query required" };
        }

        // 🔹 STEP 1: Generate Embedding (Titan)
        const embeddingResponse = await bedrock.send(
            new InvokeModelCommand({
                modelId: "amazon.titan-embed-text-v1",
                contentType: "application/json",
                accept: "application/json",
                body: JSON.stringify({
                    inputText: query
                })
            })
        );

        const embeddingBody = JSON.parse(Buffer.from(embeddingResponse.body).toString());
        const queryVector = embeddingBody.embedding;

        // 🔹 STEP 2: Search OpenSearch
        const searchResponse = await client.search({
            index: INDEX_NAME,
            body: {
                size: 3,
                query: {
                    knn: {
                        vector: {
                            vector: queryVector,
                            k: 3
                        }
                    }
                }
            }
        });

        // 🔹 STEP 3: Extract context
        const hits = searchResponse.body.hits.hits;

        const retrievedContext = hits
            .map(hit => hit._source.text)
            .join("\n\n");

        // 🔹 STEP 4: Build Prompt
        const prompt = `
You are a helpful assistant.
Answer ONLY from the context.

Context:
${retrievedContext}

Question:
${query}

Answer:
`;

        // 🔹 STEP 5: Call Titan Text Model
        const response = await bedrock.send(
            new InvokeModelCommand({
                modelId: "amazon.titan-text-express-v1",
                contentType: "application/json",
                accept: "application/json",
                body: JSON.stringify({
                    inputText: prompt,
                    textGenerationConfig: {
                        maxTokenCount: 500,
                        temperature: 0.5
                    }
                })
            })
        );

        const responseBody = JSON.parse(Buffer.from(response.body).toString());
        const answer = responseBody.results[0].outputText;

        return {
            statusCode: 200,
            body: JSON.stringify({
                answer,
                contextUsed: retrievedContext
            })
        };

    } catch (err) {
        console.error(err);

        return {
            statusCode: 500,
            body: JSON.stringify({ error: err.message })
        };
    }
};