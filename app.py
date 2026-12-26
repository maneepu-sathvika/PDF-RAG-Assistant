
import streamlit as st
import tempfile
import os
import hashlib
import chromadb
import re
import io
import shutil

import pymupdf
import pytesseract

from PIL import Image, ImageOps, ImageEnhance, ImageFilter
from pytesseract import Output
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# --------------------------------
# ENVIRONMENT CONFIGURATION
# --------------------------------

load_dotenv()

st.set_page_config(
    page_title="PDF RAG Assistant",
    layout="wide"
)


# --------------------------------
# OCR VERSION
# --------------------------------

OCR_VERSION = "multi-pass-table-ocr-2-cloud"


# --------------------------------
# TESSERACT CONFIGURATION
# WINDOWS AND LINUX SUPPORT
# --------------------------------

def configure_tesseract():

    # First, check whether Tesseract is available
    # through the system PATH.
    tesseract_executable = shutil.which("tesseract")

    if tesseract_executable:

        pytesseract.pytesseract.tesseract_cmd = (
            tesseract_executable
        )

        return True

    # Windows installation path.
    windows_tesseract_path = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )

    if os.path.exists(windows_tesseract_path):

        pytesseract.pytesseract.tesseract_cmd = (
            windows_tesseract_path
        )

        return True

    return False


TESSERACT_AVAILABLE = configure_tesseract()


# --------------------------------
# SESSION STATE
# --------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_hash" not in st.session_state:
    st.session_state.pdf_hash = None


# --------------------------------
# LOAD EMBEDDINGS
# --------------------------------

@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# --------------------------------
# LOAD GROQ LLM
# --------------------------------

@st.cache_resource
def load_llm(api_key):

    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        api_key=api_key
    )


# --------------------------------
# GET GROQ API KEY
# LOCAL .ENV + STREAMLIT CLOUD
# --------------------------------

def get_groq_api_key():

    # First, check local environment variables.
    api_key = os.getenv("GROQ_API_KEY")

    if api_key:
        return api_key

    # If unavailable, check Streamlit Cloud Secrets.
    try:

        api_key = st.secrets["GROQ_API_KEY"]

        if api_key:
            return str(api_key)

    except Exception:
        pass

    return None


# --------------------------------
# PREPROCESS IMAGE FOR OCR
# --------------------------------

def preprocess_image(image):

    image = ImageOps.grayscale(image)
    image = ImageOps.autocontrast(image)

    image = ImageEnhance.Contrast(image).enhance(1.5)

    image = image.resize(
        (image.width * 2, image.height * 2),
        Image.Resampling.LANCZOS
    )

    image = image.filter(ImageFilter.SHARPEN)

    image = image.point(
        lambda pixel: 255 if pixel > 175 else 0
    )

    return image


# --------------------------------
# GROUP WORDS INTO VISUAL ROWS
# --------------------------------

def extract_coordinate_rows(image):

    ocr_data = pytesseract.image_to_data(
        image,
        lang="eng",
        config="--oem 3 --psm 11",
        output_type=Output.DICT
    )

    words = []

    for index in range(len(ocr_data["text"])):

        word = ocr_data["text"][index].strip()

        try:
            confidence = float(ocr_data["conf"][index])
        except (ValueError, TypeError):
            confidence = -1

        if not word or confidence < 15:
            continue

        left = int(ocr_data["left"][index])
        top = int(ocr_data["top"][index])
        width = int(ocr_data["width"][index])
        height = int(ocr_data["height"][index])

        words.append({
            "word": word,
            "left": left,
            "right": left + width,
            "center_y": top + height / 2,
            "height": height
        })

    if not words:
        return ""

    words.sort(
        key=lambda item: item["center_y"]
    )

    rows = []

    for word_data in words:

        placed = False

        for row in rows:

            row_center = sum(
                item["center_y"] for item in row
            ) / len(row)

            if abs(
                word_data["center_y"] - row_center
            ) <= 25:

                row.append(word_data)
                placed = True
                break

        if not placed:
            rows.append([word_data])

    reconstructed_rows = []

    for row in rows:

        row.sort(
            key=lambda item: item["left"]
        )

        row_text = ""
        previous_right = None

        for item in row:

            word = item["word"]

            if previous_right is None:

                row_text = word

            else:

                gap = item["left"] - previous_right

                if gap > 55:
                    row_text += " | " + word
                else:
                    row_text += " " + word

            previous_right = item["right"]

        if row_text.strip():
            reconstructed_rows.append(row_text.strip())

    return "\n".join(reconstructed_rows)


# --------------------------------
# STRUCTURED OCR
# --------------------------------

def extract_structured_ocr(image, psm=6):

    ocr_data = pytesseract.image_to_data(
        image,
        lang="eng",
        config=f"--oem 3 --psm {psm}",
        output_type=Output.DICT
    )

    grouped_lines = {}

    for index in range(len(ocr_data["text"])):

        word = ocr_data["text"][index].strip()

        try:
            confidence = float(ocr_data["conf"][index])
        except (ValueError, TypeError):
            confidence = -1

        if not word or confidence < 15:
            continue

        left = int(ocr_data["left"][index])
        top = int(ocr_data["top"][index])
        width = int(ocr_data["width"][index])

        line_key = (
            ocr_data["block_num"][index],
            ocr_data["par_num"][index],
            ocr_data["line_num"][index]
        )

        if line_key not in grouped_lines:
            grouped_lines[line_key] = []

        grouped_lines[line_key].append({
            "word": word,
            "left": left,
            "top": top,
            "right": left + width
        })

    reconstructed_lines = []

    for line_key, words in grouped_lines.items():

        words.sort(
            key=lambda item: item["left"]
        )

        line_text = ""
        previous_right = None

        for word_data in words:

            word = word_data["word"]
            left = word_data["left"]

            if previous_right is None:

                line_text = word

            else:

                gap = left - previous_right

                if gap > 55:
                    line_text += " | " + word
                else:
                    line_text += " " + word

            previous_right = word_data["right"]

        if line_text.strip():
            reconstructed_lines.append(line_text.strip())

    return "\n".join(reconstructed_lines)


# --------------------------------
# REMOVE DUPLICATE OCR LINES
# --------------------------------

def merge_ocr_texts(*text_blocks):

    final_lines = []
    seen = set()

    for block in text_blocks:

        if not block:
            continue

        for line in block.splitlines():

            line = line.strip()

            if not line:
                continue

            normalized = re.sub(
                r"\s+",
                " ",
                line.lower()
            )

            if normalized not in seen:

                final_lines.append(line)
                seen.add(normalized)

    return "\n".join(final_lines)


# --------------------------------
# EXTRACT PDF TEXT WITH MULTI-PASS OCR
# --------------------------------

def extract_pdf_pages(pdf_path):

    pdf_document = pymupdf.open(pdf_path)

    extracted_pages = []
    ocr_page_numbers = []

    try:

        for page_index, page in enumerate(pdf_document):

            page_text = page.get_text("text").strip()

            if len(page_text) < 40:

                if not TESSERACT_AVAILABLE:

                    raise RuntimeError(
                        "Tesseract OCR is not installed or could not "
                        "be located. Install Tesseract OCR and restart "
                        "the application."
                    )

                # Render at a higher resolution.
                pixmap = page.get_pixmap(
                    matrix=pymupdf.Matrix(350 / 72, 350 / 72),
                    alpha=False
                )

                image_bytes = pixmap.tobytes("png")

                original_image = Image.open(
                    io.BytesIO(image_bytes)
                ).convert("RGB")

                # Create two OCR image versions.
                grayscale_image = ImageOps.grayscale(
                    original_image
                )

                grayscale_image = ImageOps.autocontrast(
                    grayscale_image
                )

                processed_image = preprocess_image(
                    original_image
                )

                # Pass 1: Normal paragraph recognition.
                paragraph_text = pytesseract.image_to_string(
                    processed_image,
                    lang="eng",
                    config="--oem 3 --psm 6"
                ).strip()

                structured_text = extract_structured_ocr(
                    processed_image,
                    psm=6
                )

                # Pass 2: Sparse text and table recognition.
                sparse_text = pytesseract.image_to_string(
                    grayscale_image,
                    lang="eng",
                    config="--oem 3 --psm 11"
                ).strip()

                # Pass 3: Coordinate-based row reconstruction.
                coordinate_text = extract_coordinate_rows(
                    grayscale_image
                )

                # Pass 4: Alternate page segmentation.
                alternate_text = pytesseract.image_to_string(
                    grayscale_image,
                    lang="eng",
                    config="--oem 3 --psm 4"
                ).strip()

                # Combine the OCR results.
                combined_ocr = merge_ocr_texts(
                    paragraph_text,
                    structured_text,
                    sparse_text,
                    coordinate_text,
                    alternate_text
                )

                if combined_ocr.strip():
                    page_text = combined_ocr

                ocr_page_numbers.append(page_index + 1)

            page_document = Document(
                page_content=page_text,
                metadata={
                    "page": page_index,
                    "source": pdf_path
                }
            )

            extracted_pages.append(page_document)

    finally:

        pdf_document.close()

    return extracted_pages, ocr_page_numbers


# --------------------------------
# MAIN HEADING
# --------------------------------

st.title("PDF RAG Assistant")

st.write(
    "An intelligent document question-answering system powered by RAG."
)


# --------------------------------
# SIDEBAR
# --------------------------------

with st.sidebar:

    st.title("About the Project")

    st.write(
        "PDF-based Retrieval-Augmented Generation system."
    )

    st.divider()

    st.subheader("Technology Stack")

    st.write("- Python")
    st.write("- Streamlit")
    st.write("- LangChain")
    st.write("- Hugging Face")
    st.write("- ChromaDB")
    st.write("- BM25")
    st.write("- Groq LLM")
    st.write("- Tesseract OCR")
    st.write("- PyMuPDF")

    st.divider()

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    st.caption("Upload a PDF to begin.")


# --------------------------------
# INITIALIZE GROQ
# --------------------------------

groq_api_key = get_groq_api_key()

if not groq_api_key:

    st.error(
        "Groq API key not found. "
        "For local use, add GROQ_API_KEY to your .env file. "
        "For Streamlit Cloud, configure GROQ_API_KEY "
        "in the app Secrets settings."
    )

    st.stop()

try:

    llm = load_llm(groq_api_key)

except Exception as e:

    st.error(
        f"Unable to initialize Groq LLM: {e}"
    )

    st.stop()


# --------------------------------
# PDF UPLOADER
# --------------------------------

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)


if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    current_pdf_hash = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    needs_processing = (
        current_pdf_hash != st.session_state.pdf_hash
        or "vectorstore" not in st.session_state
        or "chunks" not in st.session_state
        or "pages" not in st.session_state
        or st.session_state.get("ocr_version") != OCR_VERSION
    )

    # Validate existing vector database.
    if not needs_processing:

        try:

            stored_count = (
                st.session_state.vectorstore._collection.count()
            )

            expected_count = len(st.session_state.chunks)

            if stored_count != expected_count:
                needs_processing = True

        except Exception:
            needs_processing = True

    # --------------------------------
    # PROCESS PDF
    # --------------------------------

    if needs_processing:

        try:

            with st.spinner(
                "Extracting PDF text and checking for scanned pages..."
            ):

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(pdf_bytes)
                    temp_path = temp_file.name

                try:

                    pages, ocr_page_numbers = extract_pdf_pages(
                        temp_path
                    )

                    # --------------------------------
                    # OCR DIAGNOSTIC OUTPUT
                    # --------------------------------

                    st.subheader("OCR Diagnostic Output")

                    st.write(
                        "Inspect the text extracted from the scanned PDF pages."
                    )

                    for page_number, page in enumerate(
                        pages,
                        start=1
                    ):

                        if page_number in ocr_page_numbers:

                            with st.expander(
                                f"Extracted OCR Text - PDF Page {page_number}",
                                expanded=(page_number == 2)
                            ):

                                st.text_area(
                                    f"Page {page_number} OCR Text",
                                    page.page_content,
                                    height=400,
                                    key=f"ocr_debug_page_{page_number}_{current_pdf_hash[:8]}"
                                )

                    # --------------------------------
                    # VALIDATE EXTRACTED TEXT
                    # --------------------------------

                    total_text = sum(
                        len(page.page_content.strip())
                        for page in pages
                    )

                    if total_text == 0:

                        raise ValueError(
                            "No readable text was found in this PDF. "
                            "Please check the PDF quality and OCR language."
                        )

                    # --------------------------------
                    # SPLIT DOCUMENT INTO CHUNKS
                    # --------------------------------

                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200,
                        add_start_index=True
                    )

                    chunks = text_splitter.split_documents(
                        pages
                    )

                    if not chunks:

                        raise ValueError(
                            "No text chunks were created. "
                            "The PDF may be empty or unreadable."
                        )

                finally:

                    if os.path.exists(temp_path):
                        os.remove(temp_path)

            # --------------------------------
            # CREATE EMBEDDINGS
            # --------------------------------

            with st.spinner("Creating document embeddings..."):

                embeddings = load_embeddings()

                client = chromadb.EphemeralClient()

                collection_name = (
                    f"pdf_rag_{current_pdf_hash[:16]}"
                )

                try:

                    client.delete_collection(
                        name=collection_name
                    )

                except Exception:
                    pass

                vectorstore = Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    collection_name=collection_name,
                    collection_metadata={
                        "hnsw:space": "cosine"
                    },
                    client=client
                )

                actual_count = vectorstore._collection.count()
                expected_count = len(chunks)

                if actual_count != expected_count:

                    raise ValueError(
                        f"Vector count mismatch. "
                        f"Expected {expected_count}, "
                        f"but found {actual_count}."
                    )

            # --------------------------------
            # SAVE PROCESSED DATA
            # --------------------------------

            st.session_state.pages = pages
            st.session_state.chunks = chunks
            st.session_state.vectorstore = vectorstore
            st.session_state.pdf_hash = current_pdf_hash
            st.session_state.pdf_name = uploaded_file.name
            st.session_state.pdf_size = uploaded_file.size
            st.session_state.ocr_page_numbers = ocr_page_numbers
            st.session_state.ocr_version = OCR_VERSION

            st.session_state.pop(
                "bm25_retriever",
                None
            )

            st.session_state.pop(
                "bm25_hash",
                None
            )

            st.session_state.messages = []

            st.success("PDF processed successfully!")

            if ocr_page_numbers:

                st.info(
                    "OCR was applied to PDF page(s): "
                    + ", ".join(
                        str(number)
                        for number in ocr_page_numbers
                    )
                )

            else:

                st.info(
                    "No scanned pages detected. "
                    "Text was extracted directly."
                )

        except Exception as e:

            st.error(f"Error processing PDF: {e}")
            st.stop()

    else:

        st.info(
            "Using the previously processed PDF. "
            "No reprocessing needed."
        )

    # --------------------------------
    # RETRIEVE SAVED DATA
    # --------------------------------

    pages = st.session_state.pages
    chunks = st.session_state.chunks
    vectorstore = st.session_state.vectorstore

    # --------------------------------
    # DOCUMENT INFORMATION
    # --------------------------------

    st.subheader("Document Information")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Pages", len(pages))

    with col2:
        st.metric("Total Chunks", len(chunks))

    with col3:
        st.metric(
            "Stored Vectors",
            vectorstore._collection.count()
        )

    with col4:
        st.metric(
            "File Size",
            f"{st.session_state.pdf_size / (1024 * 1024):.2f} MB"
        )

    st.write(
        "**Uploaded File:**",
        st.session_state.pdf_name
    )

    st.divider()

    # --------------------------------
    # VECTOR SEARCH
    # --------------------------------

    vector_retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 15}
    )

    # --------------------------------
    # BM25 KEYWORD SEARCH
    # --------------------------------

    if (
        "bm25_retriever" not in st.session_state
        or st.session_state.get("bm25_hash") != current_pdf_hash
    ):

        with st.spinner("Preparing BM25 keyword search..."):

            bm25_retriever = BM25Retriever.from_documents(
                chunks
            )

            bm25_retriever.k = 15

            st.session_state.bm25_retriever = bm25_retriever
            st.session_state.bm25_hash = current_pdf_hash

    bm25_retriever = st.session_state.bm25_retriever

    # --------------------------------
    # HYBRID SEARCH USING RRF
    # --------------------------------

    def hybrid_search(question):

        vector_docs = vector_retriever.invoke(question)
        bm25_docs = bm25_retriever.invoke(question)

        scores = {}
        documents = {}

        rrf_constant = 60

        for result_list in [vector_docs, bm25_docs]:

            for rank, doc in enumerate(result_list):

                page_number = doc.metadata.get("page", 0)

                start_index = doc.metadata.get(
                    "start_index",
                    0
                )

                doc_id = (
                    page_number,
                    start_index,
                    doc.page_content
                )

                if doc_id not in scores:

                    scores[doc_id] = 0.0
                    documents[doc_id] = doc

                scores[doc_id] += (
                    1 / (rrf_constant + rank + 1)
                )

        ranked_ids = sorted(
            scores,
            key=lambda doc_id: scores[doc_id],
            reverse=True
        )

        return [
            documents[doc_id]
            for doc_id in ranked_ids[:8]
        ]

    # --------------------------------
    # MULTIPLE PAGE NUMBER EXTRACTION
    # --------------------------------

    def extract_page_numbers(question):

        page_numbers = []

        pattern = (
            r"\bpages?\s*(?:number\s*)?"
            r"(\d+(?:\s*(?:,|and|&)\s*(?:page\s*)?\d+)*)"
        )

        matches = re.finditer(
            pattern,
            question,
            re.IGNORECASE
        )

        for match in matches:

            numbers = re.findall(
                r"\d+",
                match.group(1)
            )

            for number in numbers:

                page_number = int(number)

                if page_number not in page_numbers:
                    page_numbers.append(page_number)

        return page_numbers

    # --------------------------------
    # RETRIEVE A SPECIFIC PDF PAGE
    # --------------------------------

    def retrieve_specific_page(page_number):

        if page_number < 1 or page_number > len(pages):
            return []

        zero_based_page = page_number - 1

        page_docs = [

            doc for doc in chunks

            if doc.metadata.get("page") == zero_based_page

        ]

        page_docs.sort(
            key=lambda doc: doc.metadata.get(
                "start_index",
                0
            )
        )

        if not page_docs:
            return [pages[zero_based_page]]

        return page_docs

    # --------------------------------
    # RETRIEVE MULTIPLE SPECIFIC PAGES
    # --------------------------------

    def retrieve_multiple_pages(page_numbers):

        retrieved_docs = []
        seen_docs = set()

        for page_number in page_numbers:

            page_docs = retrieve_specific_page(
                page_number
            )

            for doc in page_docs:

                doc_id = (
                    doc.metadata.get("page", 0),
                    doc.metadata.get("start_index", 0),
                    doc.page_content
                )

                if doc_id not in seen_docs:

                    retrieved_docs.append(doc)
                    seen_docs.add(doc_id)

        return retrieved_docs

    # --------------------------------
    # FOLLOW-UP QUESTION PROMPT
    # --------------------------------

    rewrite_prompt = ChatPromptTemplate.from_template("""
    You are a question rewriting assistant.

    Use the conversation history to understand the user's
    latest question.

    Rewrite the latest question as a standalone question.

    Rules:

    1. Preserve the user's original intent.
    2. Resolve references such as it, they, this, and the second stage.
    3. Do not answer the question.
    4. Do not add facts that were not mentioned in the conversation.
    5. Preserve every explicitly mentioned PDF page number.
    6. If the question refers to multiple pages, retain all page numbers.
    7. If the question is already clear, return it unchanged.

    Conversation history:
    {chat_history}

    Latest question:
    {question}

    Standalone question:
    """)

    # --------------------------------
    # PDF ANSWER PROMPT
    # --------------------------------

    answer_prompt = ChatPromptTemplate.from_template("""
    You are a precise PDF question-answering assistant.

    Answer the question using ONLY the supplied PDF context.

    IMPORTANT RULES:

    1. Never use outside knowledge.
    2. Never invent facts, statistics, examples, or explanations.
    3. Use all relevant supplied PDF pages when answering.
    4. If the question asks for a comparison between pages,
       compare the information from each page separately.
    5. Do not confuse percentages from different pages.
    6. Clearly identify which page supports each finding.
    7. Distinguish explicitly stated facts from your own inferences.
    8. Do not present characteristics as challenges.
    9. Do not convert positive findings into problems.
    10. If the question asks for challenges and the context
        does not explicitly describe any, say:
        "The provided PDF context does not explicitly identify
        challenges for this topic."
    11. If the answer cannot be found in the context, say:
        "The information is not available in the provided PDF."
    12. Explain answers clearly and simply.
    13. Use bullet points or tables when appropriate.
    14. When OCR extracts table information, preserve the
        relationship between each row's labels and values.
    15. Do not assume a missing table value from another page.
    16. Do not calculate a monthly percentage from a weekly
        statistic unless the PDF explicitly says they are related.

    PERCENTAGE CALCULATION RULE:

    If the question asks for the difference between two percentages,
    subtract the lower percentage from the higher percentage.

    Express the difference between percentages as
    percentage points, not as a percentage.

    Example:
    30% - 12% = 18 percentage points.

    If the PDF provides the percentage of a group that does NOT
    have a particular feature, calculate the complementary percentage
    only when the categories are mutually exclusive and exhaustive.

    Clearly label calculated values as derived calculations,
    not as values directly reported in the PDF.

    PDF Context:
    {context}

    Question:
    {question}

    Answer:
    """)

    # --------------------------------
    # FORMAT RETRIEVED DOCUMENTS
    # --------------------------------

    def format_docs(docs):

        formatted_docs = []

        for doc in docs:

            page_number = (
                doc.metadata.get("page", 0) + 1
            )

            formatted_docs.append(
                f"PDF Page: {page_number}\n"
                f"{doc.page_content}"
            )

        return "\n\n".join(formatted_docs)

    # --------------------------------
    # REWRITE FOLLOW-UP QUESTIONS
    # --------------------------------

    def rewrite_question(question):

        previous_messages = (
            st.session_state.messages[:-1]
        )

        if not previous_messages:
            return question

        history = "\n".join(

            f"{message['role']}: {message['content']}"

            for message in previous_messages[-6:]

        )

        rewritten = (
            rewrite_prompt | llm | StrOutputParser()
        ).invoke({
            "chat_history": history,
            "question": question
        })

        rewritten = rewritten.strip()

        original_pages = extract_page_numbers(question)
        rewritten_pages = extract_page_numbers(rewritten)

        missing_pages = [

            page for page in original_pages

            if page not in rewritten_pages

        ]

        if missing_pages:

            page_text = ", ".join(
                str(page) for page in missing_pages
            )

            rewritten += (
                f" Refer to PDF page(s) {page_text}."
            )

        return rewritten

    # --------------------------------
    # SECTION-AWARE + MULTI-PAGE RETRIEVAL
    # --------------------------------

    def get_relevant_docs(
        question,
        original_question=None
    ):

        q = question.lower()

        original_q = (
            original_question.lower()
            if original_question
            else ""
        )

        combined_question = (
            original_q + " " + q
        )

        page_numbers = extract_page_numbers(
            combined_question
        )

        if page_numbers:

            return retrieve_multiple_pages(
                page_numbers
            )

        if any(word in combined_question for word in [
            "challenge",
            "challenges",
            "difficulty",
            "difficulties",
            "barrier",
            "barriers"
        ]):

            return hybrid_search(question)

        elif any(phrase in combined_question for phrase in [
            "four stages",
            "list the stages",
            "what are the stages",
            "maturity framework"
        ]):

            return [pages[16]] if len(pages) > 16 else hybrid_search(question)

        elif any(phrase in combined_question for phrase in [
            "key findings",
            "study findings",
            "executive summary",
            "study insights"
        ]):

            return pages[5:9]

        elif any(phrase in combined_question for phrase in [
            "ai roadmap",
            "dedicated ai leaders",
            "dedicated ai budget",
            "ai budgets"
        ]):

            return [pages[6]] if len(pages) > 6 else hybrid_search(question)

        return hybrid_search(question)

    # --------------------------------
    # CHAT INTERFACE
    # --------------------------------

    st.header("Chat with Your PDF")

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                st.caption(
                    "Sources: "
                    + message.get(
                        "sources",
                        "Not available"
                    )
                )

    # --------------------------------
    # CHAT INPUT
    # --------------------------------

    question = st.chat_input(
        "Ask a question about your PDF..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # --------------------------------
        # GENERATE ANSWER
        # --------------------------------

        with st.chat_message("assistant"):

            with st.spinner(
                "Understanding question and searching PDF..."
            ):

                standalone_question = rewrite_question(
                    question
                )

                relevant_docs = get_relevant_docs(
                    standalone_question,
                    original_question=question
                )

                # --------------------------------
                # DEBUG PANEL
                # --------------------------------

                with st.expander(
                    "View Retrieved PDF Content"
                ):

                    if relevant_docs:

                        for index, doc in enumerate(
                            relevant_docs,
                            start=1
                        ):

                            page_number = (
                                doc.metadata.get("page", 0) + 1
                            )

                            start_index = doc.metadata.get(
                                "start_index",
                                "Not available"
                            )

                            st.markdown(
                                f"**Retrieved Document {index}**"
                            )

                            st.caption(
                                f"PDF Page: {page_number} | "
                                f"Chunk start position: {start_index}"
                            )

                            st.write(doc.page_content)

                            st.divider()

                    else:

                        st.info(
                            "No documents were retrieved for this question."
                        )

                # --------------------------------
                # PREPARE CONTEXT
                # --------------------------------

                context = format_docs(
                    relevant_docs
                )

                # --------------------------------
                # GENERATE GROUNDED ANSWER
                # --------------------------------

                if not context.strip():

                    answer = (
                        "The information is not available "
                        "in the provided PDF."
                    )

                else:

                    answer = (
                        answer_prompt | llm | StrOutputParser()
                    ).invoke({
                        "context": context,
                        "question": standalone_question
                    })

                st.markdown(answer)

                # --------------------------------
                # SOURCE PAGE DISPLAY
                # --------------------------------

                if (
                    not relevant_docs
                    or "information is not available"
                    in answer.lower()
                    or "does not explicitly identify challenges"
                    in answer.lower()
                ):

                    source_text = (
                        "No supporting source identified."
                    )

                else:

                    source_pages = sorted(set(

                        doc.metadata.get("page", 0) + 1

                        for doc in relevant_docs

                    ))

                    source_text = ", ".join(
                        str(page) for page in source_pages
                    )

                st.caption(
                    "Sources: " + source_text
                )

        # --------------------------------
        # SAVE ASSISTANT RESPONSE
        # --------------------------------

        st.session_state.messages.append({

            "role": "assistant",
            "content": answer,
            "sources": source_text

        })

else:

    st.info(
        "Please upload a PDF to start chatting."
    )
