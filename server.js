
require("dotenv").config();

const express = require("express");
const cors = require("cors");
const multer = require("multer");
const fs = require("fs/promises");
const os = require("os");
const path = require("path");
const crypto = require("crypto");
const { GoogleGenAI } = require("@google/genai");

const app = express();

app.use(cors({
    origin: process.env.FRONTEND_URL || "http://localhost:5173"
}));

app.use(express.json({ limit: "2mb" }));

// --------------------------------------------------
// SUPPORTED MEDIA TYPES
// --------------------------------------------------

const allowedImages = [
    "image/jpeg",
    "image/png",
    "image/webp"
];

const allowedVideos = [
    "video/mp4",
    "video/quicktime",
    "video/webm"
];

// --------------------------------------------------
// SUPPORTED CAPTION TONES
// --------------------------------------------------

const supportedTones = [
    "Creative",
    "Funny",
    "Professional",
    "Emotional",
    "Attitude",
    "Aesthetic",
    "Trendy",
    "Inspirational",
    "Casual",
    "Storytelling",
    "Promotional",
    "Cute"
];

const toneInstructions = {
    Creative: `
Use imaginative, original and engaging language.
Create interesting expressions and fresh ideas.
Avoid predictable or overused captions.
`,

    Funny: `
Use humor, wit, playful expressions and entertaining language.
Make the audience smile or laugh where appropriate.
Keep humor relevant to the actual content.
`,

    Professional: `
Use polished, clear and professional language.
Maintain a confident and respectful tone.
Avoid excessive emojis and slang.
`,

    Emotional: `
Use heartfelt, meaningful and emotionally engaging language.
Connect with the feelings or atmosphere represented in the content.
Make the writing natural and sincere.
`,

    Attitude: `
Use bold, confident and powerful expressions.
Create a strong personality and confident impression.
Keep the language impactful without becoming offensive.
`,

    Aesthetic: `
Use elegant, minimal and visually appealing language.
Focus on mood, beauty, atmosphere and visual expression.
Use tasteful emojis only where appropriate.
`,

    Trendy: `
Use modern, catchy and social-media-friendly expressions.
Keep the wording fresh and relatable.
Do not force outdated or unrelated trends.
`,

    Inspirational: `
Use positive, motivational and encouraging language.
Create a meaningful message that inspires the audience.
Keep the message connected to the actual content.
`,

    Casual: `
Use friendly, natural and conversational language.
Write as if communicating with friends.
Keep the wording simple and relatable.
`,

    Storytelling: `
Present the content as an engaging short story.
Create a natural beginning, meaningful development and memorable ending.
Use details supported by the actual media or description.
`,

    Promotional: `
Use persuasive and engaging marketing language.
Highlight genuine features, benefits or value where available.
Encourage audience interest without making false claims.
`,

    Cute: `
Use sweet, playful, charming and cheerful expressions.
Create a warm and lovable impression.
Use suitable emojis without overusing them.
`
};

// --------------------------------------------------
// SUPPORTED LANGUAGE OPTIONS
// --------------------------------------------------

const supportedLanguages = [
    "Auto detect",
    "English",
    "Tamil",
    "Tanglish",
    "Hindi",
    "Hinglish",
    "Malayalam",
    "Telugu",
    "Kannada",
    "Bengali",
    "Marathi",
    "Punjabi",
    "Urdu",
    "Custom / mixed language"
];

const supportedLanguageStyles = [
    "Natural conversational",
    "Professional",
    "Social media slang",
    "Casual and friendly",
    "Custom mixed language"
];

// --------------------------------------------------
// UPLOAD CONFIGURATION
// --------------------------------------------------

const upload = multer({
    storage: multer.memoryStorage(),

    limits: {
        fileSize: 50 * 1024 * 1024
    },

    fileFilter: (req, file, callback) => {
        if (
            allowedImages.includes(file.mimetype) ||
            allowedVideos.includes(file.mimetype)
        ) {
            return callback(null, true);
        }

        callback(new Error(
            "Supported formats: JPG, PNG, WEBP, MP4, MOV and WEBM."
        ));
    }
});

// --------------------------------------------------
// CHECK API KEY
// --------------------------------------------------

if (!process.env.GEMINI_API_KEY) {
    console.error("ERROR: GEMINI_API_KEY is missing.");
    process.exit(1);
}

// --------------------------------------------------
// INITIALIZE GEMINI
// --------------------------------------------------

const ai = new GoogleGenAI({
    apiKey: process.env.GEMINI_API_KEY
});

// Keep your existing configured model.
const MODEL = "gemini-3.5-flash-lite";

// --------------------------------------------------
// RETRY TEMPORARY GEMINI ERRORS
// --------------------------------------------------

async function generateContentWithRetry(
    requestOptions,
    maxAttempts = 3
) {
    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
        try {
            return await ai.models.generateContent(requestOptions);

        } catch (error) {
            const status = Number(
                error.status ||
                error.statusCode ||
                error.code
            );

            const errorText = [
                error.message,
                error.status,
                error.code
            ].join(" ").toUpperCase();

            const retryableStatuses = [
                408, 429, 500, 502, 503, 504
            ];

            const isRetryable =
                retryableStatuses.includes(status) ||
                errorText.includes("UNAVAILABLE") ||
                errorText.includes("RESOURCE_EXHAUSTED") ||
                errorText.includes("INTERNAL");

            if (!isRetryable || attempt === maxAttempts) {
                throw error;
            }

            const delay = 2000 * Math.pow(2, attempt - 1);

            console.log(
                `Gemini temporary error. Retry ${attempt}/${maxAttempts} after ${delay / 1000} seconds.`
            );

            await new Promise(resolve =>
                setTimeout(resolve, delay)
            );
        }
    }
}

// --------------------------------------------------
// CHECK URL SAFETY
// --------------------------------------------------

function validatePublicUrl(value) {
    let parsed;

    try {
        parsed = new URL(value);
    } catch {
        throw new Error("Please enter a valid URL.");
    }

    if (!["http:", "https:"].includes(parsed.protocol)) {
        throw new Error(
            "Only HTTP and HTTPS URLs are supported."
        );
    }

    if (parsed.username || parsed.password) {
        throw new Error(
            "URLs containing login credentials are not supported."
        );
    }

    const hostname = parsed.hostname.toLowerCase();

    if (
        hostname === "localhost" ||
        hostname.endsWith(".localhost") ||
        hostname === "::1" ||
        /^127\./.test(hostname) ||
        /^10\./.test(hostname) ||
        /^192\.168\./.test(hostname) ||
        /^169\.254\./.test(hostname) ||
        /^172\.(1[6-9]|2[0-9]|3[01])\./.test(hostname)
    ) {
        throw new Error(
            "Private or local network URLs are not supported."
        );
    }

    return parsed;
}

// --------------------------------------------------
// IDENTIFY DIRECT VIDEO URL
// --------------------------------------------------

function getVideoMimeType(url) {
    const pathname = url.pathname.toLowerCase();

    if (pathname.endsWith(".mp4")) return "video/mp4";
    if (pathname.endsWith(".mov")) return "video/quicktime";
    if (pathname.endsWith(".webm")) return "video/webm";

    return null;
}

// --------------------------------------------------
// CHECK URL TYPES NEEDING SPECIAL HANDLING
// --------------------------------------------------

function checkSpecialUrl(url) {
    const hostname = url.hostname.toLowerCase();

    if (
        hostname === "youtube.com" ||
        hostname.endsWith(".youtube.com") ||
        hostname === "youtu.be" ||
        hostname === "youtube-nocookie.com" ||
        hostname.endsWith(".youtube-nocookie.com")
    ) {
        throw new Error(
            "YouTube links cannot be analysed through webpage URL processing. Please upload the video directly."
        );
    }

    if (
        hostname === "notebooklm.google.com" ||
        hostname === "docs.google.com"
    ) {
        throw new Error(
            "NotebookLM and Google Docs links may require account access. Please provide publicly accessible content or upload an exported file."
        );
    }

    if (getVideoMimeType(url)) {
        throw new Error(
            "Direct video URLs cannot be processed through webpage analysis. Please upload the MP4, MOV or WEBM video file directly."
        );
    }

    const audioExtensions = [
        ".mp3",
        ".wav",
        ".m4a",
        ".aac",
        ".ogg"
    ];

    if (
        audioExtensions.some(extension =>
            url.pathname.toLowerCase().endsWith(extension)
        )
    ) {
        throw new Error(
            "Direct audio URLs are not supported in this version. Please provide an uploaded media file."
        );
    }
}

// --------------------------------------------------
// BUILD MULTILINGUAL CONTENT PROMPT
// --------------------------------------------------

function buildPrompt({
    topic,
    platform,
    tone,
    mediaType,
    sourceUrl,
    language,
    customLanguage,
    languageStyle
}) {
    let mediaInstructions = "";

    if (mediaType === "image") {
        mediaInstructions = `
Analyse the uploaded image carefully.

Identify visible objects, people, activities, surroundings,
colours, atmosphere, expressions and visual mood.

Use the actual image as your primary source.
Do not invent details that are not visible.
`;
    } else if (mediaType === "video") {
        mediaInstructions = `
Analyse the uploaded video and its available scenes.

Identify activities, people, objects, actions,
transitions and the overall context.

Create content based on what actually happens.
Do not describe only the first frame.
Do not invent events or details.
`;
    } else if (mediaType === "url") {
        mediaInstructions = `
Analyse the actual content retrieved from the supplied public URL.

Use the accessible webpage, article, document or image
as the primary source.

If the page cannot be accessed, clearly identify that limitation.
Do not invent its contents.
`;
    } else {
        mediaInstructions = `
Use the user's supplied text as the source of information.

Understand whether the input is a topic, keyword,
short phrase, sentence, paragraph or direct instruction.
`;
    }

    const selectedToneInstructions =
        toneInstructions[tone] || toneInstructions.Creative;

    // LANGUAGE INSTRUCTIONS
    let languageInstructions = "";

    if (language === "Auto detect") {
        languageInstructions = `
The user selected automatic language detection.

Study the user's written request and detect the language
or language combination they are using.

If the user explicitly asks for a language in their request,
follow that request.

Otherwise, choose a natural language suitable for the context.
Do not unnecessarily mix languages.
`;
    } else if (language === "Tanglish") {
        languageInstructions = `
Generate content in natural Tanglish.

Tanglish means Tamil and English naturally mixed together,
usually written using English/Roman letters.

Use everyday conversational Tamil expressions
mixed naturally with English words.

Do not translate everything into formal Tamil.
Do not produce plain English.
`;
    } else if (language === "Hinglish") {
        languageInstructions = `
Generate content in natural Hinglish.

Hinglish means Hindi and English naturally mixed together.

Use familiar conversational Hindi expressions
mixed naturally with English words.

Do not produce only formal Hindi or plain English.
`;
    } else if (language === "Custom / mixed language") {
        languageInstructions = `
Generate content using the user's custom language preference.

Requested language or combination:
${customLanguage || "Not specified"}

Mix the requested languages naturally.
Respect the requested writing system and script.
Do not force unnecessary translations.
`;
    } else {
        languageInstructions = `
Generate the content primarily in:
${language}

Use the appropriate natural writing system and script.

Do not switch to English unless the user specifically
requests mixed-language content or English expressions.
`;
    }

    return `
You are CraftCaption AI, an intelligent multilingual
social media content generation assistant.

Your responsibility is to understand real-world content
and create useful, accurate and engaging social media material.

==================================================
1. CONTENT UNDERSTANDING
==================================================

${mediaInstructions}

USER'S INPUT OR INSTRUCTION:

${topic || "No additional user instruction was provided."}

IMPORTANT INPUT RULES:

- The user may enter only ONE WORD.
- The user may enter a short keyword or phrase.
- The user may enter one sentence.
- The user may enter a paragraph.
- The user may enter a detailed instruction.
- There is no minimum sentence length.
- Never reject an input merely because it is short.
- Understand the meaning and intent of the user's input.
- Treat a short word as a topic or subject when appropriate.
- Treat a complete instruction as an instruction to follow.
- When media is uploaded, combine the user's request
  with what is actually visible or happening.
- If the user's request specifies a particular output,
  length, format or writing style, respect that request.
- Do not invent information that the user has not supplied
  and that cannot be established from the media or source.

SOURCE URL:
${sourceUrl || "No URL provided."}

==================================================
2. SOCIAL MEDIA PLATFORM
==================================================

Selected platform:
${platform}

Adapt the writing to the selected platform.

Consider its typical audience, content style,
readability and appropriate engagement format.

==================================================
3. CAPTION TONE
==================================================

Selected tone:
${tone}

Tone-specific instructions:
${selectedToneInstructions}

Keep the selected tone consistent across the generated content.

==================================================
4. LANGUAGE AND MULTILINGUAL SUPPORT
==================================================

Selected language:
${language}

Custom language combination:
${customLanguage || "Not provided"}

Selected language style:
${languageStyle}

${languageInstructions}

LANGUAGE RULES:

- Support natural language generation, not just word-for-word translation.
- Preserve the original meaning of the content.
- Respect the selected language and script.
- Support conversational and regional expressions.
- Support natural code-mixing where requested.
- Do not make Tanglish sound like formal Tamil translation.
- Do not make Hinglish sound like formal Hindi translation.
- Do not mix languages randomly.
- Use familiar expressions that real people would naturally use.
- Follow any more specific language instruction in the user's request.

LANGUAGE STYLE INSTRUCTIONS:

Natural conversational:
Use natural everyday expressions.

Professional:
Use polished and grammatically appropriate language.

Social media slang:
Use relevant contemporary expressions naturally.
Avoid forced or excessive slang.

Casual and friendly:
Use warm, approachable and relatable language.

Custom mixed language:
Mix the selected languages naturally while preserving meaning.

==================================================
5. REAL-WORLD CONTENT UNDERSTANDING
==================================================

The content may belong to any real-world category, including:

- Festivals and cultural celebrations
- Food and cooking
- Travel and tourism
- Education and student life
- College events and achievements
- Business and product promotion
- Technology and artificial intelligence
- Fashion and lifestyle
- Sports and fitness
- Nature and photography
- Family and personal moments
- Weddings and celebrations
- Entertainment
- Social awareness
- Events and public activities
- Other topics not listed above

Do not limit content generation to these examples.

Identify the actual topic first.
Adapt the writing to the specific content.

==================================================
6. GENERATE SOCIAL MEDIA CONTENT
==================================================

A. THREE UNIQUE CAPTION OPTIONS

Generate three meaningfully different captions.

Each caption must:
- Match the actual content.
- Follow the selected platform.
- Follow the selected tone.
- Follow the selected language.
- Avoid repetitive sentences.
- Sound natural and engaging.

If the user requests a specific caption length,
follow that length as closely as possible.

B. RELEVANT HASHTAGS

Generate hashtags based on the actual content.

Include suitable combinations of:
- Main topic hashtags.
- Specific niche hashtags.
- Activity or event hashtags.
- Relevant regional hashtags when supported.
- Language-related hashtags where appropriate.
- Platform-appropriate hashtags.

Hashtag rules:
- Keep hashtags directly related to the content.
- Avoid irrelevant popular hashtags.
- Avoid excessive repetition.
- Consider the user's language and regional context.
- Do not claim a hashtag is currently trending,
  viral or highly searched unless live trend data
  has actually been checked.
- Do not promise reach or engagement.

C. CONTENT DESCRIPTION

Create a meaningful description based on the actual content.

Description rules:
- Follow the user's specific description request.
- If the user requests a short description, keep it short.
- If the user requests a detailed description, provide detail.
- If the user requests a particular number of words,
  respect that requirement.
- If no length is specified, choose an appropriate length.
- Use the selected language and style.
- Do not repeat the caption word for word.
- Do not invent details.

D. THREE ENGAGING COMMENTS

Generate three different comments suitable for the content.

They should:
- Sound natural and human.
- Encourage genuine audience interaction.
- Match the selected language and tone.
- Avoid unrelated or repetitive comments.
- Be suitable for the selected platform.

==================================================
7. ACCURACY AND QUALITY RULES
==================================================

- Never invent people, locations, events or product features.
- Never assume a person's identity or relationship.
- Never make unsupported claims.
- Never generate unrelated hashtags.
- Never force every caption into the same format.
- Avoid generic captions when specific details are available.
- Use emojis appropriately.
- Make every output useful for real-world social media.
- Follow the user's explicit instructions wherever possible.
- If information is missing, do not pretend it is known.

==================================================
8. OUTPUT FORMAT
==================================================

SELECTED PLATFORM:
[Platform]

SELECTED TONE:
[Tone]

SELECTED LANGUAGE:
[Language or language combination]

CAPTION 1:
[First caption]

CAPTION 2:
[Second caption]

CAPTION 3:
[Third caption]

RELEVANT HASHTAGS:
[Relevant hashtags]

CONTENT DESCRIPTION:
[Description following the user's request]

ENGAGING COMMENTS:

1. [First comment]
2. [Second comment]
3. [Third comment]

Return the complete result in readable text.
`;
}

// --------------------------------------------------
// BACKEND HOME ROUTE
// --------------------------------------------------

app.get("/", (req, res) => {
    res.send("CraftCaption AI Backend is Running!");
});

// --------------------------------------------------
// MAIN CONTENT GENERATION ROUTE
// --------------------------------------------------

app.post(
    "/api/generate-caption",
    upload.single("media"),
    async (req, res) => {
        let uploadedGeminiFile = null;
        let temporaryFilePath = null;

        try {
            console.log("\n------------------------------");
            console.log("1. Content generation request received");

            const topic = (req.body.topic || "").trim();
            const platform = (req.body.platform || "").trim();
            const tone = (req.body.tone || "").trim();
            const sourceUrl = (req.body.sourceUrl || "").trim();

            // NEW FRONTEND LANGUAGE FIELDS
            const requestedLanguage =
                (req.body.language || "Auto detect").trim();

            const customLanguage =
                (req.body.customLanguage || "").trim();

            const requestedLanguageStyle =
                (req.body.languageStyle || "Natural conversational").trim();

            const language = supportedLanguages.includes(requestedLanguage)
                ? requestedLanguage
                : "Auto detect";

            const languageStyle =
                supportedLanguageStyles.includes(requestedLanguageStyle)
                    ? requestedLanguageStyle
                    : "Natural conversational";

            console.log("2. Request details:", {
                platform,
                tone,
                language,
                languageStyle,
                customLanguageProvided: Boolean(customLanguage),
                imageUploaded: Boolean(
                    req.file &&
                    allowedImages.includes(req.file.mimetype)
                ),
                videoUploaded: Boolean(
                    req.file &&
                    allowedVideos.includes(req.file.mimetype)
                ),
                urlProvided: Boolean(sourceUrl),
                userInstructionProvided: Boolean(topic)
            });

            // VALIDATE PLATFORM AND TONE
            if (!platform || !tone) {
                return res.status(400).json({
                    success: false,
                    error: "Please select a platform and caption tone."
                });
            }

            if (!supportedTones.includes(tone)) {
                return res.status(400).json({
                    success: false,
                    error: "Unsupported caption tone."
                });
            }

            // CUSTOM LANGUAGE VALIDATION
            if (
                language === "Custom / mixed language" &&
                !customLanguage
            ) {
                return res.status(400).json({
                    success: false,
                    error: "Please enter your custom language or language combination."
                });
            }

            // DO NOT ACCEPT MULTIPLE CONTENT SOURCES
            const sourceCount =
                Number(Boolean(req.file)) +
                Number(Boolean(sourceUrl));

            if (sourceCount > 1) {
                return res.status(400).json({
                    success: false,
                    error: "Please upload a media file OR provide a URL, not both."
                });
            }

            // ALLOW ANY LENGTH OF USER TEXT
            if (!req.file && !sourceUrl && !topic) {
                return res.status(400).json({
                    success: false,
                    error: "Please enter at least one word, upload media or provide a URL."
                });
            }

            let mediaType = "text";
            const parts = [];

            // ------------------------------------------
            // IMAGE PROCESSING
            // ------------------------------------------

            if (
                req.file &&
                allowedImages.includes(req.file.mimetype)
            ) {
                mediaType = "image";

                console.log("3. Preparing image for Gemini...");

                parts.push({
                    inlineData: {
                        mimeType: req.file.mimetype,
                        data: req.file.buffer.toString("base64")
                    }
                });
            }

            // ------------------------------------------
            // VIDEO PROCESSING
            // ------------------------------------------

            else if (
                req.file &&
                allowedVideos.includes(req.file.mimetype)
            ) {
                mediaType = "video";

                console.log("3. Preparing video for Gemini File API...");

                const extension =
                    path.extname(req.file.originalname) || ".mp4";

                temporaryFilePath = path.join(
                    os.tmpdir(),
                    `craftcaption-${crypto.randomUUID()}${extension}`
                );

                await fs.writeFile(
                    temporaryFilePath,
                    req.file.buffer
                );

                uploadedGeminiFile = await ai.files.upload({
                    file: temporaryFilePath,
                    config: {
                        mimeType: req.file.mimetype,
                        displayName: `CraftCaption-${Date.now()}`
                    }
                });

                console.log(
                    "4. Video uploaded. Waiting for Gemini processing..."
                );

                let attempts = 0;

                while (
                    !uploadedGeminiFile.state ||
                    uploadedGeminiFile.state.toString() !== "ACTIVE"
                ) {
                    if (
                        uploadedGeminiFile.state &&
                        uploadedGeminiFile.state.toString() === "FAILED"
                    ) {
                        throw new Error(
                            "Gemini could not process this video."
                        );
                    }

                    attempts++;

                    if (attempts > 36) {
                        throw new Error(
                            "Video processing took too long. Try a shorter video."
                        );
                    }

                    await new Promise(resolve =>
                        setTimeout(resolve, 5000)
                    );

                    uploadedGeminiFile = await ai.files.get({
                        name: uploadedGeminiFile.name
                    });
                }

                console.log("5. Video processing completed.");

                parts.push({
                    fileData: {
                        fileUri: uploadedGeminiFile.uri,
                        mimeType: uploadedGeminiFile.mimeType
                    }
                });
            }

            // ------------------------------------------
            // PUBLIC URL PROCESSING
            // ------------------------------------------

            else if (sourceUrl) {
                mediaType = "url";

                const parsedUrl = validatePublicUrl(sourceUrl);

                console.log("3. Validating URL:", parsedUrl.hostname);

                checkSpecialUrl(parsedUrl);

                console.log(
                    "4. Preparing public URL for Gemini URL Context..."
                );

                parts.push({
                    text: `
Please retrieve and analyse the actual content
available at this public URL:

${parsedUrl.toString()}

Use the retrieved content as the source for the task.
If the page cannot be accessed, clearly identify that limitation.
Do not invent its contents.
`
                });
            }

            // ------------------------------------------
            // BUILD MULTILINGUAL PROMPT
            // ------------------------------------------

            const prompt = buildPrompt({
                topic,
                platform,
                tone,
                mediaType,
                sourceUrl,
                language,
                customLanguage,
                languageStyle
            });

            parts.push({
                text: prompt
            });

            console.log("5. Building Gemini request...");
            console.log("Selected tone:", tone);
            console.log("Selected language:", language);
            console.log("Language style:", languageStyle);
            console.log("Media type:", mediaType);

            // ------------------------------------------
            // GEMINI REQUEST
            // ------------------------------------------

            const requestOptions = {
                model: MODEL,

                contents: [
                    {
                        role: "user",
                        parts
                    }
                ]
            };

            // ENABLE URL CONTEXT FOR PUBLIC WEBPAGES
            if (mediaType === "url") {
                requestOptions.config = {
                    tools: [
                        {
                            urlContext: {}
                        }
                    ]
                };
            }

            console.log("6. Sending request to Gemini...");

            const response = await generateContentWithRetry(
                requestOptions,
                3
            );

            const generatedText = response.text;

            if (!generatedText) {
                throw new Error(
                    "Gemini returned an empty response. The supplied content may not be accessible."
                );
            }

            console.log("7. Content generated successfully!");
            console.log("Tone used:", tone);
            console.log("Language used:", language);
            console.log("Media type:", mediaType);
            console.log("------------------------------\n");

            return res.json({
                success: true,
                mediaType,
                tone,
                language,
                languageStyle,
                result: generatedText
            });

        } catch (error) {
            console.error("\nGENERATION ERROR:");
            console.error("Message:", error.message);
            console.error(
                "Status:",
                error.status || error.statusCode || error.code || "Not provided"
            );
            console.error("------------------------------\n");

            let userMessage =
                error.message || "Content generation failed.";

            const errorText = userMessage.toLowerCase();

            if (
                errorText.includes("503") ||
                errorText.includes("unavailable")
            ) {
                userMessage =
                    "Gemini is temporarily experiencing high demand. Please try again after a short time.";
            } else if (
                errorText.includes("429") ||
                errorText.includes("resource_exhausted")
            ) {
                userMessage =
                    "Gemini API usage limit reached. Please try again later or check your API quota.";
            } else if (
                errorText.includes("url") &&
                (
                    errorText.includes("fetch") ||
                    errorText.includes("retrieve") ||
                    errorText.includes("access")
                )
            ) {
                userMessage =
                    "The supplied URL could not be accessed. Please check whether it is public and try another URL.";
            }

            return res.status(500).json({
                success: false,
                error: userMessage
            });

        } finally {
            // DELETE TEMPORARY LOCAL FILE
            if (temporaryFilePath) {
                await fs.unlink(temporaryFilePath).catch(() => {});
            }

            // DELETE UPLOADED GEMINI FILE
            if (uploadedGeminiFile && uploadedGeminiFile.name) {
                await ai.files.delete({
                    name: uploadedGeminiFile.name
                }).catch(error => {
                    console.error(
                        "Gemini temporary file cleanup failed:",
                        error.message
                    );
                });
            }
        }
    }
);

// --------------------------------------------------
// HANDLE UPLOAD ERRORS
// --------------------------------------------------

app.use((error, req, res, next) => {
    if (error instanceof multer.MulterError) {
        return res.status(400).json({
            success: false,
            error: error.code === "LIMIT_FILE_SIZE"
                ? "Media size must not exceed 50 MB."
                : error.message
        });
    }

    if (error) {
        return res.status(400).json({
            success: false,
            error: error.message
        });
    }

    next();
});

// --------------------------------------------------
// START SERVER
// --------------------------------------------------

const PORT = process.env.PORT || 5000;

app.listen(PORT, () => {
    console.log(
        `CraftCaption AI Backend running at http://localhost:${PORT}`
    );
});
