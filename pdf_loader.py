#pdf_loader.py, where we’ll:
#✅ Load a PDF
#✅ Extract its text
#✅ Chunk it into overlapping pieces (for better context during retrieval)

import pdfplumber  #to extract text from PDF files

def extract_text_from_pdf(pdf_path):   # a function to extract text from a PDF file
    all_text = ""
    with pdfplumber.open(pdf_path) as pdf:  # open the PDF file     'with' statement ensures the file is closed afterward.
        for page in pdf.pages: # iterate through each page    
            text = page.extract_text()  # extract text from the page
            if text:  # check if text is not None
                all_text += text + "\n"  # extract text and handle None
    return all_text.strip()  # return the text without leading/trailing whitespace  

def chunk_text(text, chunk_size=500, overlap=100):  # a function to chunk text into overlapping pieces
   chunks = []
   start = 0
   while start < len(text):
       end = start+chunk_size # calculate the end index for the chunk
       chunk = text[start:end]  # extract a chunk of text
       chunks.append(chunk) # add the chunk to the list
       start += chunk_size - overlap    # Moves the window forward with overlap.
   return chunks # return the list of text chunks

def load_and_chunk_pdf(pdf_path):   #Loads the PDF  #loads and chunks together
    text = extract_text_from_pdf(pdf_path)  #Extracts all text  # extract text from the PDF
    chunks = chunk_text(text) #Chunks it    # chunk the text into overlapping pieces
    return chunks # return the list of text chunks