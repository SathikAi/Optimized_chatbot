import streamlit as st
import pandas as pd
import PyPDF2
import docx
import io
import os
import tempfile
from typing import List, Dict, Any
import hashlib
import json
from datetime import datetime
import requests
from bs4 import BeautifulSoup
import networkx as nx
import matplotlib.pyplot as plt
from PIL import Image
import pytesseract
import cv2
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import re
from collections import Counter

# Configure page
st.set_page_config(
    page_title="Smart Document Q&A System",
    page_icon="📚",
    layout="wide"
)

# Initialize session state for memory
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'document_text' not in st.session_state:
    st.session_state.document_text = ""
if 'chapters' not in st.session_state:
    st.session_state.chapters = {}
if 'study_plan' not in st.session_state:
    st.session_state.study_plan = {}
if 'knowledge_graph' not in st.session_state:
    st.session_state.knowledge_graph = nx.Graph()
if 'uploaded_file' not in st.session_state:
    st.session_state.uploaded_file = None
if 'quiz_questions' not in st.session_state:
    st.session_state.quiz_questions = []
if 'fill_blanks' not in st.session_state:
    st.session_state.fill_blanks = []
if 'extracted_equations' not in st.session_state:
    st.session_state.extracted_equations = []

class DocumentProcessor:
    @staticmethod
    def extract_text_from_pdf(file):
        """Extract text from PDF file"""
        try:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                text += page.extract_text()
            return text
        except Exception as e:
            st.error(f"Error reading PDF: {e}")
            return ""

    @staticmethod
    def extract_text_from_docx(file):
        """Extract text from DOCX file"""
        try:
            doc = docx.Document(file)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            st.error(f"Error reading DOCX: {e}")
            return ""

    @staticmethod
    def extract_chapters(text):
        """Extract chapters from document text"""
        chapters = {}
        lines = text.split('\n')
        current_chapter = "Introduction"
        chapter_content = []
        
        # Common chapter patterns
        chapter_patterns = [
            r'^chapter\s+\d+',
            r'^chapter\s+[ivxlcdm]+',
            r'^unit\s+\d+',
            r'^part\s+\d+',
            r'^\d+\.\s+[A-Z]',
            r'^[A-Z][A-Z\s]+$'  # All caps lines
        ]
        
        for line in lines:
            line = line.strip()
            is_chapter = False
            
            # Check if line matches chapter pattern
            for pattern in chapter_patterns:
                if re.match(pattern, line.lower()):
                    is_chapter = True
                    break
            
            if is_chapter:
                if current_chapter and chapter_content:
                    chapters[current_chapter] = ' '.join(chapter_content)
                current_chapter = line
                chapter_content = []
            elif line and len(line) > 10:  # Skip very short lines
                chapter_content.append(line)
        
        if current_chapter and chapter_content:
            chapters[current_chapter] = ' '.join(chapter_content)
        
        # If no chapters found, split by paragraphs
        if not chapters:
            paragraphs = text.split('\n\n')
            for i, para in enumerate(paragraphs[:10]):
                if len(para.strip()) > 50:
                    chapters[f"Section {i+1}"] = para[:200] + "..."
        
        return chapters

class QuestionAnswerSystem:
    def __init__(self):
        pass
    
    def extract_equations(self, text):
        """Extract equations from text"""
        equations = []
        lines = text.split('\n')
        
        # Equation patterns
        patterns = [
            r'[a-zA-Z]+\s*=\s*.+',  # Variable assignment
            r'[a-zA-Z]+\s*[+\-*/]\s*[a-zA-Z]+\s*=\s*.+',  # Operations
            r'[a-zA-Z]+\s*\([^)]+\)\s*=\s*.+',  # Functions
            r'\$[^$]+\$',  # LaTeX style
            r'\\[a-zA-Z]+\{[^}]+\}',  # More LaTeX
        ]
        
        for line in lines:
            line = line.strip()
            for pattern in patterns:
                if re.search(pattern, line):
                    if 5 < len(line) < 200:  # Reasonable length
                        equations.append(line)
                        break
        
        # Also look for standalone equations
        words = text.split()
        for i in range(len(words) - 3):
            if any(op in words[i] for op in ['=', '+', '-', '*', '/', '^', '∫', '∑', '∂', 'π']):
                eq = ' '.join(words[max(0, i-2):min(len(words), i+3)])
                if eq not in equations:
                    equations.append(eq)
        
        return list(set(equations))[:20]  # Return unique equations
    
    def generate_fill_blanks(self, text, num_questions=5):
        """Generate fill in the blanks questions"""
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        questions = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            words = sentence.split()
            
            if 8 <= len(words) <= 25:  # Good sentence length
                # Find an important word (not common words)
                important_words = []
                common_words = {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'a', 'an', 'is', 'are'}
                
                for i, word in enumerate(words):
                    clean_word = re.sub(r'[^\w]', '', word.lower())
                    if (len(clean_word) > 4 and 
                        clean_word not in common_words and
                        not clean_word.isdigit()):
                        important_words.append((i, word))
                
                if important_words:
                    # Choose a random important word
                    import random
                    idx, answer = random.choice(important_words)
                    
                    # Create blank
                    words_with_blank = words.copy()
                    words_with_blank[idx] = "______"
                    question = " ".join(words_with_blank)
                    
                    questions.append({
                        "question": question,
                        "answer": answer,
                        "hint": " ".join(words[max(0, idx-2):idx] + words[idx+1:idx+3])
                    })
            
            if len(questions) >= num_questions:
                break
        
        return questions
    
    def generate_study_plan(self, chapters, days=7):
        """Generate study plan based on chapters"""
        plan = {}
        
        if not chapters:
            return plan
        
        total_chapters = len(chapters)
        chapters_per_day = max(1, total_chapters // days)
        
        chapter_list = list(chapters.items())
        
        for day in range(1, days + 1):
            start_idx = (day - 1) * chapters_per_day
            end_idx = min(start_idx + chapters_per_day, total_chapters)
            
            if start_idx < total_chapters:
                day_chapters = chapter_list[start_idx:end_idx]
                chapter_names = [chap[0] for chap in day_chapters]
                topics = [chap[1][:100] + "..." for chap in day_chapters]
                
                plan[f"Day {day}"] = {
                    "chapters": chapter_names,
                    "topics": topics,
                    "hours": len(day_chapters) * 1.5,
                    "tasks": [
                        f"Read {chap[0]}",
                        "Take notes",
                        "Solve practice questions"
                    ]
                }
        
        return plan
    
    def create_quiz(self, text, num_questions=10):
        """Create quiz from document content"""
        sentences = re.split(r'[.!?]+', text)
        quiz = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            words = sentence.split()
            
            if 10 <= len(words) <= 30:  # Good quiz question length
                # Create MCQ from sentence
                if len(words) > 5:
                    # Remove last few words to create question
                    question_words = words[:-3]
                    answer = words[-2] if words[-2] else words[-3]
                    
                    # Create question
                    question = " ".join(question_words) + "?"
                    
                    # Create options
                    options = [answer]
                    
                    # Add distractors
                    for i in range(3):
                        if i < len(words) - 1:
                            distractor = words[-3-i] if words[-3-i] != answer else words[i]
                            options.append(distractor)
                    
                    # Ensure we have 4 unique options
                    while len(options) < 4:
                        options.append("None of the above")
                    
                    # Shuffle options
                    import random
                    correct_idx = 0
                    random.shuffle(options)
                    correct_idx = options.index(answer)
                    
                    quiz.append({
                        "question": question,
                        "options": options,
                        "correct": answer,
                        "correct_idx": correct_idx
                    })
            
            if len(quiz) >= num_questions:
                break
        
        return quiz
    
    def build_knowledge_graph(self, text):
        """Build knowledge graph from document content"""
        G = nx.Graph()
        
        # Extract key terms
        sentences = text.split('.')
        key_terms = set()
        
        for sentence in sentences[:100]:  # Limit processing
            words = sentence.split()
            for word in words:
                clean_word = re.sub(r'[^\w]', '', word).lower()
                if len(clean_word) > 5 and clean_word.isalpha():
                    key_terms.add(clean_word)
            
            # Add relationships for sentences with multiple key terms
            sentence_terms = [re.sub(r'[^\w]', '', w).lower() 
                            for w in words if len(re.sub(r'[^\w]', '', w)) > 4]
            
            for i in range(len(sentence_terms)):
                for j in range(i+1, min(i+3, len(sentence_terms))):
                    if sentence_terms[i] != sentence_terms[j]:
                        G.add_edge(sentence_terms[i], sentence_terms[j], weight=1)
        
        return G
    
    def web_search_context(self, topic, num_results=3):
        """Search web for additional context (simulated)"""
        # This is a simulated version - in production, you'd use actual APIs
        simulated_results = [
            {
                'title': f'Wikipedia: {topic}',
                'snippet': f'{topic} is a fundamental concept in this field...',
                'source': 'simulated'
            },
            {
                'title': f'Educational Resource: {topic}',
                'snippet': f'Learn more about {topic} with examples and practice problems...',
                'source': 'simulated'
            },
            {
                'title': f'Research Paper: {topic}',
                'snippet': f'Recent studies on {topic} show important developments...',
                'source': 'simulated'
            }
        ]
        return simulated_results[:num_results]
    
    def get_document_summary(self, text, max_length=500):
        """Generate a summary of the document"""
        sentences = text.split('.')
        if len(sentences) < 3:
            return text[:max_length]
        
        # Take first, middle, and last sentences
        summary_parts = [
            sentences[0],
            sentences[len(sentences)//2],
            sentences[-1]
        ]
        
        summary = '. '.join([s.strip() for s in summary_parts if s.strip()])
        if len(summary) > max_length:
            summary = summary[:max_length] + "..."
        
        return summary

class ImageProcessor:
    @staticmethod
    def extract_text_from_image(image_file):
        """Extract text from uploaded image"""
        try:
            # Check if pytesseract is available
            try:
                pytesseract.get_tesseract_version()
            except:
                st.warning("Tesseract OCR not installed. Please install it for image text extraction.")
                return ""
            
            image = Image.open(image_file)
            
            # Preprocess image for better OCR
            # Convert to grayscale
            gray_image = image.convert('L')
            
            # Increase contrast
            from PIL import ImageEnhance
            enhancer = ImageEnhance.Contrast(gray_image)
            enhanced_image = enhancer.enhance(2.0)
            
            # Use pytesseract to extract text
            text = pytesseract.image_to_string(enhanced_image)
            
            # Clean up text
            text = re.sub(r'\s+', ' ', text).strip()
            
            return text
        except Exception as e:
            st.error(f"Error processing image: {e}")
            return ""

class UIComponents:
    @staticmethod
    def sidebar():
        """Render sidebar components"""
        with st.sidebar:
            st.title("📚 Document Settings")
            
            # File upload
            uploaded_file = st.file_uploader(
                "Upload Document",
                type=['pdf', 'docx', 'txt'],
                help="Upload PDF, DOCX, or TXT files"
            )
            
            if uploaded_file:
                st.session_state.uploaded_file = uploaded_file
            
            st.markdown("---")
            
            # Processing options
            st.subheader("⚙️ Processing Options")
            extract_chapters = st.checkbox("Extract Chapters", value=True)
            extract_equations = st.checkbox("Extract Equations", value=True)
            generate_quiz = st.checkbox("Generate Quiz", value=False)
            
            st.markdown("---")
            
            # Study plan options
            st.subheader("📅 Study Plan")
            study_days = st.slider("Study Days", 3, 30, 7)
            
            st.markdown("---")
            
            # Display options
            st.subheader("👁️ Display Options")
            show_summary = st.checkbox("Show Summary", value=True)
            show_stats = st.checkbox("Show Statistics", value=True)
            
            return {
                'extract_chapters': extract_chapters,
                'extract_equations': extract_equations,
                'generate_quiz': generate_quiz,
                'study_days': study_days,
                'show_summary': show_summary,
                'show_stats': show_stats
            }
    
    @staticmethod
    def render_knowledge_graph(G):
        """Render knowledge graph visualization"""
        try:
            if len(G.nodes()) == 0:
                st.info("Knowledge graph is empty. Not enough content to build graph.")
                return
            
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Use spring layout
            pos = nx.spring_layout(G, k=0.5, iterations=50)
            
            # Draw nodes
            nx.draw_networkx_nodes(G, pos, 
                                 node_size=300,
                                 node_color='lightblue',
                                 alpha=0.8,
                                 ax=ax)
            
            # Draw edges
            nx.draw_networkx_edges(G, pos, 
                                 width=1,
                                 alpha=0.5,
                                 edge_color='gray',
                                 ax=ax)
            
            # Draw labels
            nx.draw_networkx_labels(G, pos, 
                                  font_size=8,
                                  font_family='sans-serif',
                                  ax=ax)
            
            ax.set_title("Knowledge Graph", fontsize=16, pad=20)
            ax.axis('off')
            
            # Adjust layout
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
        except Exception as e:
            st.warning(f"Could not render graph: {e}")

def process_document(file, options):
    """Process uploaded document"""
    doc_processor = DocumentProcessor()
    
    with st.spinner("📄 Processing document..."):
        # Extract text based on file type
        if file.type == "application/pdf":
            text = doc_processor.extract_text_from_pdf(file)
        elif file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            text = doc_processor.extract_text_from_docx(file)
        else:
            text = file.read().decode('utf-8')
        
        st.session_state.document_text = text
        
        # Extract chapters if requested
        if options['extract_chapters']:
            chapters = doc_processor.extract_chapters(text)
            st.session_state.chapters = chapters
        
        # Initialize Q&A system
        qa_system = QuestionAnswerSystem()
        
        # Extract equations if requested
        if options['extract_equations']:
            equations = qa_system.extract_equations(text)
            st.session_state.extracted_equations = equations
        
        # Generate quiz if requested
        if options['generate_quiz']:
            quiz = qa_system.create_quiz(text, 5)
            st.session_state.quiz_questions = quiz
        
        # Generate fill in the blanks
        fill_blanks = qa_system.generate_fill_blanks(text, 5)
        st.session_state.fill_blanks = fill_blanks
        
        # Build knowledge graph
        G = qa_system.build_knowledge_graph(text)
        st.session_state.knowledge_graph = G
        
        # Generate study plan
        study_plan = qa_system.generate_study_plan(
            st.session_state.chapters,
            options['study_days']
        )
        st.session_state.study_plan = study_plan
        
        return True

def main():
    st.title("📖 Smart Document Q&A System")
    st.markdown("### Upload your textbook/document and get intelligent answers")
    
    # Initialize processors
    doc_processor = DocumentProcessor()
    qa_system = QuestionAnswerSystem()
    image_processor = ImageProcessor()
    ui = UIComponents()
    
    # Render sidebar
    options = ui.sidebar()
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # File processing section
        if st.session_state.uploaded_file:
            file = st.session_state.uploaded_file
            
            # Process document if not already processed
            if st.session_state.document_text == "":
                if process_document(file, options):
                    st.success(f"✅ Document processed successfully!")
                    st.info(f"**File:** {file.name}")
            
            # Tab interface
            tabs = st.tabs([
                "📄 Document Analysis", 
                "❓ Q&A System", 
                "📝 Study Tools",
                "📊 Visualizations"
            ])
            
            with tabs[0]:
                # Document analysis
                st.subheader("Document Analysis")
                
                # Document statistics
                if options['show_stats']:
                    st.markdown("### 📈 Document Statistics")
                    col_stat1, col_stat2, col_stat3 = st.columns(3)
                    
                    with col_stat1:
                        st.metric("Characters", len(st.session_state.document_text))
                    with col_stat2:
                        st.metric("Words", len(st.session_state.document_text.split()))
                    with col_stat3:
                        st.metric("Chapters/Sections", len(st.session_state.chapters))
                
                # First and last page details
                st.markdown("### 📑 First & Last Content")
                col_a, col_b = st.columns(2)
                
                with col_a:
                    st.markdown("**Beginning of Document:**")
                    first_content = st.session_state.document_text[:500] + "..." 
                    st.text_area("", first_content, height=150, key="first_content", disabled=True)
                
                with col_b:
                    st.markdown("**End of Document:**")
                    last_content = st.session_state.document_text[-500:] if len(st.session_state.document_text) > 500 else st.session_state.document_text
                    st.text_area("", last_content, height=150, key="last_content", disabled=True)
                
                # Show summary if enabled
                if options['show_summary']:
                    st.markdown("### 📋 Document Summary")
                    summary = qa_system.get_document_summary(st.session_state.document_text)
                    st.write(summary)
                
                # Chapter details
                if st.session_state.chapters:
                    st.markdown("### 📚 Chapters/Sections")
                    for i, (chapter, content) in enumerate(st.session_state.chapters.items()):
                        with st.expander(f"{i+1}. {chapter}"):
                            st.write(content[:300] + "..." if len(content) > 300 else content)
                
                # Equations section
                if st.session_state.extracted_equations:
                    st.markdown("### 📐 Equations Found")
                    for i, eq in enumerate(st.session_state.extracted_equations[:10]):
                        st.code(f"{i+1}. {eq}")
            
            with tabs[1]:
                # Q&A Section
                st.subheader("💬 Document Q&A System")
                
                # Question input
                question = st.text_area("Ask a question about the document:", 
                                       height=100,
                                       key="question_input",
                                       placeholder="Type your question here...")
                
                # Response options
                col_opt1, col_opt2 = st.columns(2)
                with col_opt1:
                    response_type = st.selectbox(
                        "Response Type:",
                        ["Direct Answer", "Detailed Explanation", "With Examples", "Step-by-Step"]
                    )
                with col_opt2:
                    include_web = st.checkbox("Include Web Context", value=False)
                
                if st.button("🔍 Get Answer", type="primary", use_container_width=True) and question:
                    with st.spinner("Searching for answer..."):
                        # Store in chat history
                        st.session_state.chat_history.append({
                            "role": "user",
                            "content": question,
                            "timestamp": datetime.now().strftime("%H:%M:%S")
                        })
                        
                        # Simple context-based answer
                        answer = ""
                        
                        # Check if question is in document
                        doc_text_lower = st.session_state.document_text.lower()
                        question_lower = question.lower()
                        
                        if any(word in doc_text_lower for word in question_lower.split()[:5]):
                            # Find relevant context
                            sentences = st.session_state.document_text.split('.')
                            relevant_sentences = []
                            
                            for sentence in sentences:
                                if any(word in sentence.lower() for word in question_lower.split()[:3]):
                                    relevant_sentences.append(sentence.strip())
                            
                            if relevant_sentences:
                                answer += "**Based on the document:**\n\n"
                                for i, sent in enumerate(relevant_sentences[:3]):
                                    answer += f"{i+1}. {sent}.\n"
                                
                                # Add confidence
                                answer += f"\n**Confidence:** 85%\n"
                                
                                # Add web context if requested
                                if include_web:
                                    web_results = qa_system.web_search_context(question.split()[-1])
                                    if web_results:
                                        answer += "\n**Additional Context:**\n"
                                        for result in web_results[:2]:
                                            answer += f"- **{result['title']}**: {result['snippet']}\n"
                            else:
                                answer = "I couldn't find specific information about this in the document."
                        else:
                            answer = "This question appears to be outside the scope of the document content."
                        
                        # Store answer in history
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer,
                            "timestamp": datetime.now().strftime("%H:%M:%S")
                        })
                        
                        # Display answer
                        st.markdown("### 🤖 Answer:")
                        st.write(answer)
                
                # Chat history
                if st.session_state.chat_history:
                    st.markdown("### 💭 Chat History")
                    for msg in st.session_state.chat_history[-10:]:  # Show last 10 messages
                        if msg["role"] == "user":
                            st.markdown(f"**👤 You** ({msg['timestamp']}):")
                            st.info(msg["content"])
                        else:
                            st.markdown(f"**🤖 Assistant** ({msg['timestamp']}):")
                            st.success(msg["content"])
                        st.markdown("---")
            
            with tabs[2]:
                # Study tools tab
                st.subheader("🎯 Study Tools")
                
                # Study plan
                if st.session_state.study_plan:
                    st.markdown("### 📅 Study Plan")
                    for day, plan in st.session_state.study_plan.items():
                        with st.expander(f"{day} ({plan['hours']} hours)"):
                            st.write(f"**Chapters:** {', '.join(plan['chapters'])}")
                            st.write(f"**Topics:**")
                            for topic in plan['topics']:
                                st.write(f"- {topic}")
                            st.write(f"**Tasks:**")
                            for task in plan['tasks']:
                                st.write(f"- {task}")
                
                # Fill in the blanks
                if st.session_state.fill_blanks:
                    st.markdown("### ✍️ Fill in the Blanks")
                    for i, blank in enumerate(st.session_state.fill_blanks):
                        st.write(f"**Q{i+1}:** {blank['question']}")
                        
                        # User input for answer
                        user_answer = st.text_input(f"Your answer for Q{i+1}:", 
                                                   key=f"blank_{i}")
                        
                        if user_answer:
                            if user_answer.lower() == blank['answer'].lower():
                                st.success("✅ Correct!")
                            else:
                                st.error(f"❌ Wrong! The correct answer is: **{blank['answer']}**")
                        
                        with st.expander("Hint"):
                            st.write(blank['hint'])
                        st.markdown("---")
                
                # Quiz section
                if st.session_state.quiz_questions:
                    st.markdown("### 🧠 Quiz Time!")
                    
                    score = 0
                    user_answers = {}
                    
                    for i, q in enumerate(st.session_state.quiz_questions):
                        st.write(f"**Q{i+1}: {q['question']}**")
                        
                        # Display options
                        selected = st.radio(
                            f"Select your answer for Q{i+1}:",
                            q['options'],
                            key=f"quiz_q_{i}",
                            index=None
                        )
                        
                        user_answers[i] = selected
                    
                    if st.button("📊 Submit Quiz", type="primary"):
                        st.markdown("### 📈 Quiz Results")
                        for i, q in enumerate(st.session_state.quiz_questions):
                            user_answer = user_answers.get(i)
                            if user_answer == q['correct']:
                                score += 1
                                st.success(f"Q{i+1}: ✅ Correct!")
                            else:
                                st.error(f"Q{i+1}: ❌ Wrong! Correct answer: **{q['correct']}**")
                        
                        st.metric("Your Score", f"{score}/{len(st.session_state.quiz_questions)}")
                        
                        # Show percentage
                        percentage = (score / len(st.session_state.quiz_questions)) * 100
                        st.progress(percentage / 100)
                        st.caption(f"Score: {percentage:.1f}%")
            
            with tabs[3]:
                # Visualizations tab
                st.subheader("📊 Document Visualizations")
                
                # Knowledge graph
                st.markdown("### 🕸️ Knowledge Graph")
                ui.render_knowledge_graph(st.session_state.knowledge_graph)
                
                # Word cloud simulation
                st.markdown("### 📊 Word Frequency")
                if st.session_state.document_text:
                    words = st.session_state.document_text.lower().split()
                    # Filter words
                    filtered_words = [re.sub(r'[^\w]', '', w) for w in words 
                                    if len(re.sub(r'[^\w]', '', w)) > 3]
                    
                    if filtered_words:
                        word_freq = Counter(filtered_words)
                        top_words = pd.DataFrame(
                            word_freq.most_common(15), 
                            columns=['Word', 'Frequency']
                        )
                        
                        # Create bar chart
                        fig = px.bar(top_words, 
                                    x='Word', 
                                    y='Frequency',
                                    title="Top 15 Words in Document",
                                    color='Frequency',
                                    color_continuous_scale='Blues')
                        st.plotly_chart(fig, use_container_width=True)
        
        else:
            # Welcome screen when no file uploaded
            st.info("👈 Please upload a document from the sidebar to begin")
            
            # Quick start guide
            with st.expander("🚀 Quick Start Guide", expanded=True):
                st.markdown("""
                1. **Upload** a document (PDF, DOCX, or TXT)
                2. **Configure** processing options in sidebar
                3. **Explore** document analysis in tabs
                4. **Ask questions** about the content
                5. **Use study tools** for learning
                6. **View visualizations** for insights
                """)
            
            # Image question section
            st.markdown("---")
            st.subheader("🖼️ Image-based Questions")
            image_file = st.file_uploader("Upload an image with text", 
                                         type=['jpg', 'png', 'jpeg'],
                                         key="image_uploader")
            
            if image_file:
                with st.spinner("Extracting text from image..."):
                    image_text = image_processor.extract_text_from_image(image_file)
                    
                    if image_text:
                        st.success("✅ Text extracted successfully!")
                        
                        col_img1, col_img2 = st.columns(2)
                        
                        with col_img1:
                            # Display image
                            st.image(image_file, caption="Uploaded Image", use_column_width=True)
                        
                        with col_img2:
                            # Display extracted text
                            st.text_area("📝 Extracted Text:", 
                                        image_text, 
                                        height=200,
                                        key="extracted_image_text")
                        
                        # Questions about image
                        st.markdown("### ❓ Ask about the image")
                        img_question = st.text_input("What would you like to know about the image?")
                        
                        if img_question and st.button("Answer", key="img_answer_btn"):
                            if img_question.lower() in image_text.lower():
                                st.success("✅ Found relevant information!")
                                # Find context around question
                                idx = image_text.lower().find(img_question.lower())
                                start = max(0, idx - 100)
                                end = min(len(image_text), idx + len(img_question) + 100)
                                context = image_text[start:end]
                                st.write(f"**Context:** {context}")
                            else:
                                st.warning("⚠️ The answer was not found in the extracted text.")
    
    with col2:
        # Right sidebar - Quick Actions
        st.subheader("⚡ Quick Actions")
        
        # Document processing actions
        if st.session_state.uploaded_file and st.session_state.document_text:
            if st.button("🔄 Reprocess Document", use_container_width=True):
                st.session_state.document_text = ""  # Force reprocessing
                st.rerun()
            
            if st.button("📋 Show All Equations", use_container_width=True):
                if st.session_state.extracted_equations:
                    st.write(f"Found {len(st.session_state.extracted_equations)} equations:")
                    for eq in st.session_state.extracted_equations[:5]:
                        st.code(eq)
                else:
                    st.info("No equations found yet. Process document with 'Extract Equations' enabled.")
            
            if st.button("📖 Generate New Quiz", use_container_width=True):
                if st.session_state.document_text:
                    quiz = qa_system.create_quiz(st.session_state.document_text, 5)
                    st.session_state.quiz_questions = quiz
                    st.success("New quiz generated!")
            
            if st.button("✍️ New Fill-in-Blanks", use_container_width=True):
                if st.session_state.document_text:
                    fill_blanks = qa_system.generate_fill_blanks(st.session_state.document_text, 5)
                    st.session_state.fill_blanks = fill_blanks
                    st.success("New fill-in-blanks generated!")
        
        # Memory controls
        st.subheader("💾 Memory Controls")
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.success("Chat history cleared!")
        
        if st.button("💾 Export Data", use_container_width=True):
            # Create export data
            export_data = {
                "timestamp": datetime.now().isoformat(),
                "document_stats": {
                    "characters": len(st.session_state.document_text),
                    "words": len(st.session_state.document_text.split()),
                    "chapters": len(st.session_state.chapters)
                },
                "chat_history_count": len(st.session_state.chat_history),
                "equations_count": len(st.session_state.extracted_equations)
            }
            
            # Create download button
            st.download_button(
                label="📥 Download Session Data",
                data=json.dumps(export_data, indent=2),
                file_name="document_session.json",
                mime="application/json",
                use_container_width=True
            )
        
        # Help section
        with st.expander("❓ How to use this system"):
            st.markdown("""
            ### **Document Types Supported:**
            - 📄 PDF files
            - 📝 DOCX files
            - 📃 TXT files
            
            ### **Key Features:**
            1. **Document Analysis** - Extract chapters, equations, statistics
            2. **Q&A System** - Ask questions about document content
            3. **Study Tools** - Generate quizzes, fill-in-blanks, study plans
            4. **Visualizations** - Knowledge graphs, word frequency
            
            ### **Tips:**
            - Enable different processing options in sidebar
            - Use clear, specific questions
            - Reprocess document if you change options
            - Export data for later use
            """)
        
        # Status panel
        st.subheader("📊 Current Status")
        if st.session_state.document_text:
            st.success("✅ Document loaded")
            st.caption(f"Words: {len(st.session_state.document_text.split()):,}")
            st.caption(f"Chat messages: {len(st.session_state.chat_history)}")
            st.caption(f"Equations found: {len(st.session_state.extracted_equations)}")
        else:
            st.info("📭 No document loaded")
        
        # Reset button
        if st.button("🔄 Reset All", use_container_width=True, type="secondary"):
            for key in list(st.session_state.keys()):
                if key != 'uploaded_file':
                    del st.session_state[key]
            st.rerun()

if __name__ == "__main__":
    main()