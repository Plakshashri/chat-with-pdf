const express = require('express')
const multer = require('multer')
const pdfParse = require('pdf-parse');
const fs = require('fs'); 
const {GoogleGenAI} = require('@google/genai');
const { DataAPIClient } = require('@datastax/astra-db-ts');
require('dotenv').config();

const app = express();

const upload = multer({dest: "uploads/"});

const ai = new GoogleGenAI({
    apiKey: process.env.GEMINI_API_KEY
})

async function createEmbedding(text){
    const response = await ai.models.embedContent({
        model:'gemini-embedding-2',
        contents: text,
    });

    return response.embeddings[0].values;
};

const client = new DataAPIClient(process.env.ASTRA_DB_APPLICATION_TOKEN);
const db = client.db(process.env.ASTRA_DB_API_ENDPOINT);



function cosineSimilarity(vecA, vecB){
    let dotProduct = 0;
    for(let i=0; i<vecA.length; i++){
        dotProduct += vecA[i] * vecB[i];
    }
    return dotProduct;
}

app.get('/', (req,res)=>{
    res.send('Hey I am Plaksha');   
})

app.get('/create-collection', async (req, res) => {
    try {
        await db.createCollection('pdf_docs', {
            vector: {
                dimension: 3072,
                metric: 'cosine',
            },
        });
        res.send('collection is created');
    } catch (err) {
        console.error(err);
        res.status(500).send(err.message);
    }
});


app.post('/upload', upload.single("pdf"), async (req,res)=>{
    console.log(req.body);

    try{
        const dataBuffer = fs.readFileSync(req.file.path);
        const pdfData = await pdfParse(dataBuffer);
        const text = pdfData.text;
        const chunks = text.split('\n\n').filter((chunk)=> chunk.trim()!='');

        const chunkEmbeddings = [];
        for(const chunk of chunks){
            const embedding = await createEmbedding(chunk);

            chunkEmbeddings.push({
                text: chunk,
                embedding
            });
        }

        const collection = db.collection('pdf_docs');

        const documents = chunkEmbeddings.map((item) => ({
            text: item.text,
            $vector: item.embedding,
        }));

        await collection.insertMany(documents);


        const question = req.body.question;
        const questionEmbedding = await createEmbedding(question);


        const searchResult = await collection
            .find({}, {
            sort: { $vector: questionEmbedding },
            limit: 3,
        })
        .toArray();

        const bestChunk = searchResult[0]?.text;


        const response = await ai.models.generateContent({
            model:'gemini-3.5-flash-lite',
            contents: `Answer the following question using the context: ${bestChunk} and the question is: ${question}`
        })

        res.send(response.text);

    }catch(err){
        console.log(err);
        res.status(500).send(err);
    }

    
})

app.listen(3000, ()=>{
    console.log('server is running on port 3000');
})

