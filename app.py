import streamlit as st
import pandas as pd
import os
import zipfile
import fitz
from typing import Annotated, Optional, TypedDict
from dotenv import load_dotenv  
from langchain_google_genai import ChatGoogleGenerativeAI
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("gemini")

st.set_page_config(page_title="Parcal Resumes", page_icon="📄")
st.title("📄 Parcal Resumes")
st.write("Upload a ZIP file containing resumes in PDF format")
# i need to upload zip file here
uploaded_file = st.file_uploader("Upload a zip file containing resumes in .pdf format", type=["zip"])

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

class DataProcessor(TypedDict):
    name : Annotated[str, "The name of the person"]
    age : Annotated[Optional[int], "The age of the person"]
    email : Annotated[str, "The email address of the person"]
    phone : Annotated[Optional[str], "The phone number of the person"]
    address : Annotated[Optional[str], "The physical address of the person"]
    summary : Annotated[Optional[str], "A brief summary about the person"]
    experience : Annotated[str, "Work experience details. If any experience is not there, write Fresher"]
    education : Annotated[Optional[str], "Educational background"]
    skills : Annotated[str, "List of skills"]
    certifications : Annotated[Optional[str], "Certifications obtained"]
    projects : Annotated[str, "Details of projects undertaken"]
    college_name : Annotated[Optional[str], "Name of the college attended"]
    graduation_year : Annotated[Optional[int], "Year of graduation"]
    links : Annotated[Optional[str], "Personal or professional links"]

cls = model.with_structured_output(DataProcessor)

results = []
extract_button = st.button("Extract Resumes")


if uploaded_file and extract_button:
    with zipfile.ZipFile(uploaded_file, "r") as f:
        pdf_files = [i for i in f.namelist() if i.lower().endswith(".pdf")]

        if not pdf_files:
            st.warning("No PDF files found in ZIP")
        else:
            st.success(f"Found {len(pdf_files)} PDF resumes")

            for pdf_name in pdf_files:
                # st.subheader(f"📄 {pdf_name}")

                with f.open(pdf_name) as pdf_file:
                    pdf_bytes = pdf_file.read()

                # ---- READ PDF TEXT ----
                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                text = ""
                for page in doc:
                    text += page.get_text()

                # ---- GEMINI EXTRACTION ----
                with st.spinner("Analyzing resume..."):
                    response = cls.invoke(text)

                # response["file_name"] = pdf_name  # track source file
                results.append(response)


# else:
    #st.warning("No PDF files found in the ZIP archive.")


if results:
    df = pd.DataFrame(results)

    st.subheader("📥 Download Resume Data")
    st.download_button(
        label="Download CSV",
        data=df.to_csv(index=False),
        file_name="parsed_resumes.csv",
        mime="text/csv"
    )


