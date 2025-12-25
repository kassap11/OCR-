import streamlit as st
import cv2
import numpy as np
import json
import html
from datetime import datetime
import pandas as pd
from vision_logic import run_project_logic_with_details

# Page Configuration
st.set_page_config(
    page_title="Advanced OCR + AI Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon=None
)

# Custom CSS for enhanced UI
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    .stProgress > div > div > div {
        background-color: #667eea;
    }
    .ocr-text-display {
        font-family: 'Courier New', monospace;
        font-size: 14px;
        line-height: 1.6;
        white-space: pre-wrap;
        word-wrap: break-word;
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.25rem;
        border: 1px solid #b3d9e6;
        color: #000000 !important;
    }
    .ai-text-display {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        font-size: 15px;
        line-height: 1.8;
        color: #000000 !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'processing_history' not in st.session_state:
    st.session_state.processing_history = []
if 'batch_results' not in st.session_state:
    st.session_state.batch_results = []
if 'total_processed' not in st.session_state:
    st.session_state.total_processed = 0

# Sidebar Configuration
with st.sidebar:
    st.header("Settings & Configuration")
    
    # Processing Mode
    processing_mode = st.radio(
        "Processing Mode",
        ["Single Image", "Batch Processing"],
        help="Choose between processing one image or multiple images at once"
    )
    
    st.divider()
    
    st.divider()
    
    # Image Preprocessing Options
    st.subheader("Image Preprocessing")
    enable_preprocessing = st.checkbox("Enable Preprocessing", value=True)
    
    if enable_preprocessing:
        brightness = st.slider("Brightness", -50, 50, 0)
        contrast = st.slider("Contrast", 0.5, 2.0, 1.0, 0.1)
        rotation = st.slider("Rotation (degrees)", -180, 180, 0, 5)
    
    st.divider()
    
    # OpenAI Settings
    st.subheader("AI Settings")
    model_choice = st.selectbox(
        "OpenAI Model",
        ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo"],
        index=0,
        help="Choose the OpenAI model for analysis"
    )
    
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.7,
        step=0.1,
        help="Controls randomness in AI responses"
    )
    
    max_tokens = st.number_input(
        "Max Tokens",
        min_value=100,
        max_value=4000,
        value=1000,
        step=100
    )
    
    st.divider()
    
    # Export Options
    st.subheader("Export Options")
    export_format = st.multiselect(
        "Export Formats",
        ["TXT", "JSON", "CSV"],
        default=["TXT"]
    )
    
    st.divider()
    
    # Statistics
    st.subheader("Statistics")
    st.metric("Total Processed", st.session_state.total_processed)
    if st.button("Clear History"):
        st.session_state.processing_history = []
        st.session_state.batch_results = []
        st.session_state.total_processed = 0
        st.rerun()

# Main Content
st.markdown('<h1 class="main-header">Advanced OCR + AI Analysis</h1>', unsafe_allow_html=True)
st.markdown("### Upload images for intelligent OCR extraction and AI-powered analysis")

# Tabs for different views
tab1, tab2, tab3, tab4 = st.tabs(["Upload & Process", "Batch Results", "History", "About"])

with tab1:
    if processing_mode == "Single Image":
        uploaded_file = st.file_uploader(
            "Upload Image",
            type=["png", "jpg", "jpeg", "bmp", "tiff", "webp"],
            help="Upload a single image for OCR and AI analysis"
        )
        
        if uploaded_file is not None:
            # Display original image
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            # Apply preprocessing if enabled
            if enable_preprocessing:
                if brightness != 0:
                    image_bgr = cv2.convertScaleAbs(image_bgr, alpha=1, beta=brightness)
                if contrast != 1.0:
                    image_bgr = cv2.convertScaleAbs(image_bgr, alpha=contrast, beta=0)
                if rotation != 0:
                    h, w = image_bgr.shape[:2]
                    M = cv2.getRotationMatrix2D((w/2, h/2), rotation, 1)
                    image_bgr = cv2.warpAffine(image_bgr, M, (w, h))
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Original Image")
                st.image(
                    cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"File: {uploaded_file.name}",
                    use_container_width=True
                )

            with col2:
                st.subheader("Processing Options")
                auto_process = st.checkbox("Auto-process on upload", value=False)
            
            if st.button("Run Full Analysis", type="primary", use_container_width=True) or auto_process:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    status_text.text("Processing...")
                    progress_bar.progress(50)
                    
                    # Run actual processing
                    processed_img, ocr_text, ai_result, details = run_project_logic_with_details(
                        image_bgr, 
                        model=model_choice,
                        temperature=temperature,
                        max_tokens=max_tokens
                    )
                    
                    progress_bar.progress(100)
                    
                    # Display results
                    st.success("Analysis completed successfully!")
                    
                    # Results in columns
                    result_col1, result_col2 = st.columns(2)
                    
                    with result_col1:
                        st.subheader("Processed Image")
                        st.image(processed_img, use_container_width=True, caption="Preprocessed image")
                        
                        # OCR Text with enhanced formatting
                        st.subheader("OCR Extracted Text")
                        
                        # Text formatting options
                        ocr_format_col1, ocr_format_col2 = st.columns(2)
                        with ocr_format_col1:
                            ocr_wrap_text = st.checkbox("Word Wrap", value=True, key="ocr_wrap")
                        with ocr_format_col2:
                            ocr_font_size = st.selectbox("Font Size", ["Small", "Medium", "Large"], index=1, key="ocr_font")
                        
                        # Enhanced OCR text display
                        ocr_text_escaped = html.escape(ocr_text if ocr_text else "No text detected")
                        st.markdown(f"""
                        <div style="background-color: #e8f4f8; padding: 1rem; border-radius: 0.5rem; border-left: 4px solid #667eea; margin: 1rem 0;">
                             <div class="ocr-text-display" style="font-size: {'12px' if ocr_font_size == 'Small' else '14px' if ocr_font_size == 'Medium' else '16px'}; white-space: {'pre-wrap' if ocr_wrap_text else 'pre'}; color: #000000 !important;">
{ocr_text_escaped}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Action buttons for OCR
                        ocr_btn_col1, ocr_btn_col2 = st.columns(2)
                        with ocr_btn_col1:
                            st.download_button(
                                label="Download OCR Text",
                                data=ocr_text,
                                file_name=f"ocr_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                                mime="text/plain",
                                use_container_width=True
                            )
                        with ocr_btn_col2:
                            if st.button("Copy to Clipboard", key="copy_ocr", use_container_width=True):
                                st.code(ocr_text, language=None)
                                st.success("Text copied! (Use Ctrl+C on the code block above)")
                    
                    with result_col2:
                        st.subheader("AI Analysis Result")
                        
                        # AI text formatting options
                        ai_format_col1, ai_format_col2 = st.columns(2)
                        with ai_format_col1:
                            ai_view_mode = st.radio("View Mode", ["Formatted", "Raw Text"], index=0, key="ai_view", horizontal=True)
                        with ai_format_col2:
                            ai_font_size = st.selectbox("Font Size", ["Small", "Medium", "Large"], index=1, key="ai_font")
                        
                        # Enhanced AI text display
                        if ai_view_mode == "Formatted":
                            st.markdown(f"""
                            <div style="background-color: #f3e8ff; padding: 1rem; border-radius: 0.5rem; border-left: 4px solid #764ba2; margin: 1rem 0;">
                            </div>
                            """, unsafe_allow_html=True)
                            st.markdown(ai_result)
                        else:
                            # Raw text view
                            ai_text_escaped = html.escape(ai_result)
                            st.markdown(f"""
                            <div style="background-color: #f3e8ff; padding: 1rem; border-radius: 0.5rem; border-left: 4px solid #764ba2; margin: 1rem 0;">
                                <div class="ocr-text-display" style="font-size: {'12px' if ai_font_size == 'Small' else '14px' if ai_font_size == 'Medium' else '16px'}; color: #212529 !important;">
{ai_text_escaped}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # Action buttons for AI
                        ai_btn_col1, ai_btn_col2 = st.columns(2)
                        with ai_btn_col1:
                            st.download_button(
                                label="Download AI Analysis",
                                data=ai_result,
                                file_name=f"ai_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                                mime="text/plain",
                                use_container_width=True
                            )
                        with ai_btn_col2:
                            if st.button("Copy to Clipboard", key="copy_ai", use_container_width=True):
                                st.code(ai_result, language=None)
                                st.success("Text copied! (Use Ctrl+C on the code block above)")
                    
                    # Metrics
                    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
                    with metric_col1:
                        st.metric("Text Length", len(ocr_text))
                    with metric_col2:
                        st.metric("Words Detected", len(ocr_text.split()))
                    with metric_col3:
                        st.metric("AI Response Length", len(ai_result))
                    with metric_col4:
                        st.metric("Processing Time", f"{details.get('processing_time', 0):.2f}s")
                    
                    # Export options
                    if export_format:
                        st.subheader("Export Results")
                        export_cols = st.columns(len(export_format))
                        
                        for idx, fmt in enumerate(export_format):
                            with export_cols[idx]:
                                if fmt == "JSON":
                                    json_data = {
                                        "timestamp": datetime.now().isoformat(),
                                        "filename": uploaded_file.name,
                                        "ocr_text": ocr_text,
                                        "ai_analysis": ai_result,
                                        "details": details
                                    }
                                    st.download_button(
                                        label=f"{fmt}",
                                        data=json.dumps(json_data, indent=2, ensure_ascii=False),
                                        file_name=f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                                        mime="application/json"
                                    )
                                elif fmt == "TXT":
                                    combined_text = f"OCR Text:\n{ocr_text}\n\nAI Analysis:\n{ai_result}"
                                    st.download_button(
                                        label=f"{fmt}",
                                        data=combined_text,
                                        file_name=f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                                        mime="text/plain"
                                    )
                                elif fmt == "CSV":
                                    df = pd.DataFrame([{
                                        "Timestamp": datetime.now().isoformat(),
                                        "Filename": uploaded_file.name,
                                        "OCR_Text": ocr_text,
                                        "AI_Analysis": ai_result
                                    }])
                                    csv = df.to_csv(index=False)
                                    st.download_button(
                                        label=f"{fmt}",
                                        data=csv,
                                        file_name=f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                        mime="text/csv"
                                    )
                    
                    # Save to history
                    history_entry = {
                        "timestamp": datetime.now().isoformat(),
                        "filename": uploaded_file.name,
                        "ocr_text": ocr_text,
                        "ai_result": ai_result,
                        "details": details
                    }
                    st.session_state.processing_history.append(history_entry)
                    st.session_state.total_processed += 1
                    
                    progress_bar.empty()
                    status_text.empty()
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    st.exception(e)
                    progress_bar.empty()
                    status_text.empty()
    
    else:  # Batch Processing
        st.subheader("Batch Processing Mode")
        uploaded_files = st.file_uploader(
            "Upload Multiple Images",
            type=["png", "jpg", "jpeg", "bmp", "tiff", "webp"],
            accept_multiple_files=True,
            help="Upload multiple images for batch processing"
        )
        
        if uploaded_files:
            st.info(f"{len(uploaded_files)} file(s) ready for processing")
            
            if st.button("Process All Images", type="primary", use_container_width=True):
                batch_results = []
                total_files = len(uploaded_files)
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for idx, uploaded_file in enumerate(uploaded_files):
                    try:
                        status_text.text(f"Processing {idx + 1}/{total_files}: {uploaded_file.name}")
                        
                        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                        image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                        
                        # Apply preprocessing
                        if enable_preprocessing:
                            if brightness != 0:
                                image_bgr = cv2.convertScaleAbs(image_bgr, alpha=1, beta=brightness)
                            if contrast != 1.0:
                                image_bgr = cv2.convertScaleAbs(image_bgr, alpha=contrast, beta=0)
                            if rotation != 0:
                                h, w = image_bgr.shape[:2]
                                M = cv2.getRotationMatrix2D((w/2, h/2), rotation, 1)
                                image_bgr = cv2.warpAffine(image_bgr, M, (w, h))
                        
                        processed_img, ocr_text, ai_result, details = run_project_logic_with_details(
                            image_bgr,
                            model=model_choice,
                            temperature=temperature,
                            max_tokens=max_tokens
                        )
                        
                        batch_results.append({
                            "filename": uploaded_file.name,
                            "ocr_text": ocr_text,
                            "ai_result": ai_result,
                            "details": details,
                            "timestamp": datetime.now().isoformat()
                        })
                        
                        progress_bar.progress((idx + 1) / total_files)
                        
                    except Exception as e:
                        batch_results.append({
                            "filename": uploaded_file.name,
                            "error": str(e),
                            "timestamp": datetime.now().isoformat()
                        })
                
                st.session_state.batch_results = batch_results
                st.session_state.total_processed += total_files
                st.success(f"Batch processing completed! {len(batch_results)} files processed.")
                progress_bar.empty()
                status_text.empty()
                st.rerun()

with tab2:
    st.subheader("Batch Processing Results")
    
    if st.session_state.batch_results:
        # Summary table
        df_data = []
        for result in st.session_state.batch_results:
            df_data.append({
                "Filename": result.get("filename", "Unknown"),
                "Status": "Success" if "error" not in result else "Error",
                "OCR Length": len(result.get("ocr_text", "")),
                "AI Length": len(result.get("ai_result", "")),
                "Timestamp": result.get("timestamp", "")
            })
        
        df = pd.DataFrame(df_data)
        st.dataframe(df, use_container_width=True)
        
        # Detailed results
        st.subheader("Detailed Results")
        for idx, result in enumerate(st.session_state.batch_results):
            with st.expander(f"{result.get('filename', f'File {idx+1}')} - {result.get('timestamp', '')[:19]}"):
                if "error" in result:
                    st.error(f"Error: {result['error']}")
                else:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("#### OCR Text")
                        ocr_text_batch = result.get("ocr_text", "")
                        ocr_text_batch_escaped = html.escape(ocr_text_batch)
                        st.markdown(f"""
                        <div style="background-color: #e8f4f8; padding: 1rem; border-radius: 0.5rem; border-left: 4px solid #667eea; max-height: 200px; overflow-y: auto;">
                             <pre style="font-family: 'Courier New', monospace; font-size: 13px; line-height: 1.6; white-space: pre-wrap; word-wrap: break-word; margin: 0; color: #000000 !important;">{ocr_text_batch_escaped}</pre>
                        </div>
                        """, unsafe_allow_html=True)
                        st.download_button(
                            label="Download OCR",
                            data=ocr_text_batch,
                            file_name=f"ocr_{result.get('filename', f'file_{idx}')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                            mime="text/plain",
                            key=f"dl_ocr_{idx}"
                        )
                    with col2:
                        st.markdown("#### AI Analysis")
                        ai_text_batch = result.get("ai_result", "")
                        st.markdown(f"""
                        <div style="background-color: #f3e8ff; padding: 1rem; border-radius: 0.5rem; border-left: 4px solid #764ba2; max-height: 200px; overflow-y: auto;">
                        </div>
                        """, unsafe_allow_html=True)
                        st.markdown(ai_text_batch)
                        st.download_button(
                            label="Download AI",
                            data=ai_text_batch,
                            file_name=f"ai_{result.get('filename', f'file_{idx}')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                            mime="text/plain",
                            key=f"dl_ai_{idx}"
                        )
        
        # Export batch results
        if st.button("Export All Results as JSON"):
            json_data = json.dumps(st.session_state.batch_results, indent=2, ensure_ascii=False)
            st.download_button(
                label="Download JSON",
                data=json_data,
                file_name=f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
    else:
        st.info("No batch results yet. Process some images in the Upload & Process tab.")

with tab3:
    st.subheader("Processing History")
    
    if st.session_state.processing_history:
        # History timeline
        st.info(f"Showing last {min(10, len(st.session_state.processing_history))} entries. Total: {len(st.session_state.processing_history)}")
        
        for idx, entry in enumerate(reversed(st.session_state.processing_history[-10:])):  # Show last 10
            timestamp = entry.get('timestamp', 'Unknown time')
            filename = entry.get('filename', 'Unknown file')
            display_time = timestamp[:19] if len(timestamp) > 19 else timestamp
            
            with st.expander(f"{display_time} - {filename}"):
                # Display metadata
                if 'details' in entry:
                    details = entry['details']
                    meta_col1, meta_col2, meta_col3 = st.columns(3)
                    with meta_col1:
                        st.metric("Words", details.get('word_count', 0))
                    with meta_col2:
                        st.metric("Processing Time", f"{details.get('processing_time', 0):.2f}s")
                    with meta_col3:
                        st.metric("Model", details.get('model_used', 'N/A'))

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("#### OCR Text")
                    ocr_text_hist = entry.get("ocr_text", "")
                    ocr_text_hist_escaped = html.escape(ocr_text_hist)
                    st.markdown(f"""
                    <div style="background-color: #e8f4f8; padding: 1rem; border-radius: 0.5rem; border-left: 4px solid #667eea; max-height: 150px; overflow-y: auto;">
                         <pre style="font-family: 'Courier New', monospace; font-size: 12px; line-height: 1.5; white-space: pre-wrap; word-wrap: break-word; margin: 0; color: #000000 !important;">{ocr_text_hist_escaped}</pre>
                    </div>
                    """, unsafe_allow_html=True)
                with col2:
                    st.markdown("#### AI Analysis")
                    ai_text_hist = entry.get("ai_result", "")
                    st.markdown(f"""
                    <div style="background-color: #f3e8ff; padding: 1rem; border-radius: 0.5rem; border-left: 4px solid #764ba2; max-height: 150px; overflow-y: auto;">
                    </div>
                    """, unsafe_allow_html=True)
                    st.markdown(ai_text_hist)
                
                # Action buttons
                action_col1, action_col2 = st.columns(2)
                with action_col1:
                    if st.button("View Full OCR", key=f"view_ocr_{idx}"):
                        st.code(ocr_text_hist, language=None)
                with action_col2:
                    if st.button("View Full AI", key=f"view_ai_{idx}"):
                        st.code(ai_text_hist, language=None)
    else:
        st.info("No processing history yet. Start processing images to see history here.")

with tab4:
    st.subheader("About This Application")
    st.markdown("""
    ### Advanced OCR + AI Analysis Tool
    
    This application provides advanced OCR (Optical Character Recognition) capabilities 
    combined with AI-powered analysis using Google Cloud Vision API and OpenAI.
    
    #### Features:
    - **Single & Batch Processing**: Process one or multiple images at once
    - **Advanced Preprocessing**: Adjust brightness, contrast, and rotation
    - **Multiple Export Formats**: Export results as TXT, JSON, CSV, or PDF
    - **Processing History**: Track all your processed images
    - **Real-time Progress**: See detailed progress during processing
    - **Customizable AI Settings**: Adjust model, temperature, and token limits
    
    #### Technologies Used:
    - **Streamlit**: Modern web interface
    - **Google Cloud Vision API**: Advanced OCR capabilities
    - **OpenAI GPT**: Intelligent text analysis
    - **OpenCV**: Image preprocessing
    
    #### Usage Tips:
    1. Upload images in supported formats (PNG, JPG, JPEG, BMP, TIFF, WEBP)
    2. Adjust preprocessing settings if needed
    3. Choose your preferred AI model and settings
    4. Process and export results in your preferred format
    
    For best results, ensure images are clear and text is well-lit.
    """)
 