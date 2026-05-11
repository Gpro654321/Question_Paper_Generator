import streamlit as st
import pandas as pd
import random
from ortools.sat.python import cp_model

# ==========================================
# 1. DATA FETCHING (Excel Upload)
# ==========================================
def fetch_data_from_excel(uploaded_file):
    """Reads the Blueprint and Topic sheets directly from an uploaded Excel file."""
    # Use pandas ExcelFile to read multiple sheets efficiently
    xls = pd.ExcelFile(uploaded_file)
    
    if "Blueprint" not in xls.sheet_names:
        raise ValueError("The uploaded Excel file MUST contain a sheet named 'Blueprint'.")
        
    blueprint_df = pd.read_excel(xls, sheet_name="Blueprint")
    
    questions = []
    for i in range(1, 11):
        sheet_name = f"Topic {i}"
        if sheet_name in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet_name)
            df['Topic'] = i
            questions.append(df)
            
    if not questions:
        raise ValueError("Could not find any sheets named 'Topic 1', 'Topic 2', etc.")
        
    questions_df = pd.concat(questions, ignore_index=True)
    return blueprint_df, questions_df

# ==========================================
# 2. CONSTRAINT PARSING
# ==========================================
def parse_constraints(blueprint_df):
    constraints = {'global': {}, 'mark_scheme': {}, 'blooms': {}, 'topics': {}, 'subtopics': {}}
    for _, row in blueprint_df.iterrows():
        # Pandas might read empty cells as NaN, handle it safely
        if pd.isna(row.get('Constraint Category')):
            continue
            
        cat = row['Constraint Category']
        param = row['Target Parameter']
        op = row['Operator']
        val = float(row['Target Value'])
        
        if cat == 'Global': constraints['global'][param] = {'op': op, 'val': val}
        elif cat == 'Mark Scheme': constraints['mark_scheme'][param] = {'op': op, 'val': val}
        elif cat == 'Blooms': constraints['blooms'][param] = {'op': op, 'val': val}
        elif cat == 'Topic Weight': constraints['topics'][param] = {'op': op, 'val': val}
        elif cat == 'Subtopic Weight': constraints['subtopics'][param] = {'op': op, 'val': val}
    return constraints

# ==========================================
# 3. OR-TOOLS SOLVER LOGIC
# ==========================================
def solve_model(questions_df, parsed_c, target_marks, counts):
    model = cp_model.CpModel()
    x = {idx: model.NewBoolVar(f'q_{idx}') for idx in questions_df.index}
    
    mark_map = {
        'E': int(parsed_c['mark_scheme'].get('E', {}).get('val', 10)),
        'SN': int(parsed_c['mark_scheme'].get('SN', {}).get('val', 6)),
        'RO': int(parsed_c['mark_scheme'].get('RO', {}).get('val', 5)),
        'MCQ': int(parsed_c['mark_scheme'].get('MCQ', {}).get('val', 1))
    }
    questions_df['Marks'] = questions_df['Question type'].map(mark_map)
    
    # Hard Constraints
    total_marks_expr = sum(x[idx] * questions_df.loc[idx, 'Marks'] for idx in questions_df.index)
    model.Add(total_marks_expr == target_marks)
    
    for q_type, count in counts.items():
        type_indices = questions_df[questions_df['Question type'] == q_type].index
        model.Add(sum(x[idx] for idx in type_indices) == count)

    # Soft Constraints (Penalties)
    penalties = []
    
    # Bloom's
    crit_tags = ['Analyze', 'Evaluate', 'Create']
    crit_indices = questions_df[questions_df['Blooms taxonomy type'].isin(crit_tags)].index
    if 'Analyze_Evaluate_Create' in parsed_c['blooms']:
        crit_target = round((parsed_c['blooms']['Analyze_Evaluate_Create']['val'] / 100.0) * target_marks)
        crit_under = model.NewIntVar(0, target_marks, 'crit_under')
        model.Add(sum(x[idx] * questions_df.loc[idx, 'Marks'] for idx in crit_indices) + crit_under >= crit_target)
        penalties.append(3 * crit_under) 

    # Topics
    topic_mark_targets = {} 
    for topic_param, config in parsed_c['topics'].items():
        t_num = int(topic_param.split('_')[1])
        t_target = round((config['val'] / 100.0) * target_marks)
        topic_mark_targets[t_num] = t_target
        
        t_indices = questions_df[questions_df['Topic'] == t_num].index
        t_expr = sum(x[idx] * questions_df.loc[idx, 'Marks'] for idx in t_indices)
        
        over, under = model.NewIntVar(0, target_marks, f't_{t_num}_over'), model.NewIntVar(0, target_marks, f't_{t_num}_under')
        model.Add(t_expr + under - over == t_target)
        penalties.extend([2 * over, 2 * under])

    # Subtopics
    for sub_param, config in parsed_c['subtopics'].items():
        parts = sub_param.split('_')
        t_num, s_num = int(parts[1]), int(parts[3])
        s_target = round((config['val'] / 100.0) * topic_mark_targets.get(t_num, 0))
        
        s_indices = questions_df[(questions_df['Topic'] == t_num) & (questions_df['Subtopic'] == s_num)].index
        s_expr = sum(x[idx] * questions_df.loc[idx, 'Marks'] for idx in s_indices)
        
        s_over, s_under = model.NewIntVar(0, target_marks, f's_{t_num}_{s_num}_over'), model.NewIntVar(0, target_marks, f's_{t_num}_{s_num}_under')
        model.Add(s_expr + s_under - s_over == s_target)
        penalties.extend([1 * s_over, 1 * s_under])

    # Objective: Minimize penalties + add random noise for variety
    main_objective = sum(penalties) * 1000
    random_noise = sum(x[idx] * random.randint(1, 100) for idx in questions_df.index)
    model.Minimize(main_objective + random_noise)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 30.0 
    status = solver.Solve(model)
    
    return solver, status, x, parsed_c, mark_map, topic_mark_targets

# ==========================================
# 4. OUTPUT GENERATION
# ==========================================
def generate_output_strings(solver, x, questions_df, parsed_c, target_marks, topic_mark_targets):
    selected_indices = [idx for idx in questions_df.index if solver.Value(x[idx]) == 1]
    paper_df = questions_df.loc[selected_indices].copy()
    
    # Paper Text
    paper_str = f"=========================================\n"
    paper_str += f"      QUESTION PAPER (Total: {target_marks})\n"
    paper_str += f"=========================================\n\n"
    
    for q_type in ['E', 'SN', 'RO', 'MCQ']:
        type_df = paper_df[paper_df['Question type'] == q_type]
        if not type_df.empty:
            paper_str += f"--- Section: {q_type} ({len(type_df)} Questions) ---\n"
            for _, row in type_df.sort_values(by=['Topic', 'Subtopic']).iterrows():
                paper_str += f"[{row['Marks']} Marks] ID: {row['question']} | T:{row['Topic']} | Sub:{row['Subtopic']} | {row['Blooms taxonomy type']}\n"
            paper_str += "\n"

    # Analysis Text
    analysis_str = "=== OPTIMIZATION ANALYSIS REPORT ===\n\n"
    
    analysis_str += "1 & 2. DISTRIBUTION BY QUESTION TYPE\n----------------------------------------\n"
    type_summary = paper_df.groupby('Question type').agg(Count=('question', 'count'), Total_Marks=('Marks', 'sum'))
    for idx, row in type_summary.iterrows():
        analysis_str += f"{idx}: {row['Count']} questions | {row['Total_Marks']} marks\n"

    analysis_str += "\n3. DISTRIBUTION BY BLOOM'S TAXONOMY\n----------------------------------------\n"
    blooms_marks = paper_df.groupby('Blooms taxonomy type')['Marks'].sum().to_dict()
    crit_target_pct = parsed_c['blooms'].get('Analyze_Evaluate_Create', {}).get('val', 50)
    crit_target_marks = round((crit_target_pct / 100.0) * target_marks)
    
    for b_type in ['Remember', 'Understand', 'Apply', 'Analyze', 'Evaluate', 'Create']:
        analysis_str += f"{b_type.ljust(15)}: {blooms_marks.get(b_type, 0)} marks\n"
    
    actual_crit = sum([blooms_marks.get(b, 0) for b in ['Analyze', 'Evaluate', 'Create']])
    analysis_str += f"\n[Critical Target]: >= {crit_target_marks} marks\n[Critical Actual]: {actual_crit} marks\n"

    analysis_str += "\n4. DISTRIBUTION BY TOPIC\n----------------------------------------\n"
    topic_actuals = paper_df.groupby('Topic')['Marks'].sum().to_dict()
    for t_num in range(1, 11):
        t_target = topic_mark_targets.get(t_num, 0)
        t_actual = topic_actuals.get(t_num, 0)
        analysis_str += f"Topic {str(t_num).ljust(2)}: Targeted {str(t_target).rjust(2)} | Achieved {str(t_actual).rjust(2)} | Diff: {t_actual - t_target:+}\n"

    analysis_str += "\n5. DISTRIBUTION BY SUBTOPIC (Selected)\n----------------------------------------\n"
    subtopic_actuals = paper_df.groupby(['Topic', 'Subtopic'])['Marks'].sum()
    for (t, s), m in subtopic_actuals.items():
        limit_key = f'Topic_{t}_Subtopic_{s}'
        if limit_key in parsed_c['subtopics']:
            s_pct = parsed_c['subtopics'][limit_key]['val']
            parent_targ = topic_mark_targets.get(t, 0)
            s_target = round((s_pct / 100.0) * parent_targ)
            analysis_str += f"T{t}-Sub{str(s).ljust(2)}: Targeted {str(s_target).rjust(2)} | Achieved {str(m).rjust(2)} | Diff: {m - s_target:+}\n"
        else:
            analysis_str += f"T{t}-Sub{str(s).ljust(2)}: Targeted  0 | Achieved {str(m).rjust(2)} | Diff: +{m}\n"

    return paper_str, analysis_str

# ==========================================
# 5. STREAMLIT UI
# ==========================================
st.set_page_config(page_title="OR-Tools Paper Generator", layout="wide")
st.title("📚 Automated Question Paper Generator")
st.markdown("Upload your custom Excel Blueprint and Question Bank to generate a mathematically optimized paper.")

# Main Layout
col_settings, col_results = st.columns([1, 2])

with col_settings:
    st.header("1. Upload Data")
    uploaded_file = st.file_uploader("Upload Question Bank (.xlsx)", type=["xlsx"])
    
    st.header("2. Configuration")
    with st.form("paper_form"):
        target_marks = st.number_input("Total Maximum Marks", min_value=10, value=100, step=10)
        
        st.subheader("Question Counts")
        c1, c2 = st.columns(2)
        with c1:
            num_e = st.number_input("Essay (E)", min_value=0, value=5)
            num_sn = st.number_input("Short Note (SN)", min_value=0, value=5)
        with c2:
            num_ro = st.number_input("Reasoning (RO)", min_value=0, value=2)
            num_mcq = st.number_input("MCQ", min_value=0, value=10)
            
        submit = st.form_submit_button("Optimize & Generate")

with col_results:
    st.header("3. Results")
    if submit:
        if not uploaded_file:
            st.error("⚠️ Please upload your Excel file first.")
        else:
            try:
                with st.spinner("Parsing Excel File..."):
                    blueprint_df, questions_df = fetch_data_from_excel(uploaded_file)
                    parsed_c = parse_constraints(blueprint_df)
                    
                # Math Check
                mark_e = parsed_c['mark_scheme'].get('E', {}).get('val', 10)
                mark_sn = parsed_c['mark_scheme'].get('SN', {}).get('val', 6)
                mark_ro = parsed_c['mark_scheme'].get('RO', {}).get('val', 5)
                mark_mcq = parsed_c['mark_scheme'].get('MCQ', {}).get('val', 1)
                
                expected_marks = (num_e * mark_e) + (num_sn * mark_sn) + (num_ro * mark_ro) + (num_mcq * mark_mcq)
                
                if expected_marks != target_marks:
                    st.error(f"**Math Mismatch!** Your inputs total **{expected_marks} marks**, but you targeted **{target_marks} marks**.")
                    st.info(f"Blueprint Values: E={mark_e}, SN={mark_sn}, RO={mark_ro}, MCQ={mark_mcq}")
                else:
                    with st.spinner("Running OR-Tools Solver..."):
                        counts = {'E': num_e, 'SN': num_sn, 'RO': num_ro, 'MCQ': num_mcq}
                        solver, status, x, parsed_c, mark_map, topic_mark_targets = solve_model(questions_df, parsed_c, target_marks, counts)
                        
                    if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
                        st.success(f"✅ Solution Found! (Status: {solver.StatusName(status)})")
                        
                        paper_text, analysis_text = generate_output_strings(solver, x, questions_df, parsed_c, target_marks, topic_mark_targets)
                        
                        t1, t2 = st.tabs(["📄 Question Paper", "📊 Analysis Report"])
                        
                        with t1:
                            st.download_button("⬇️ Download Paper (.txt)", data=paper_text, file_name="question_paper.txt", mime="text/plain")
                            st.text(paper_text)
                            
                        with t2:
                            st.download_button("⬇️ Download Analysis (.txt)", data=analysis_text, file_name="analysis_report.txt", mime="text/plain")
                            st.text(analysis_text)
                    else:
                        st.error("❌ Hard Failure: The solver could not find a combination of questions that fits your strict constraints.")
                        
            # THIS IS THE MISSING BLOCK!
            except Exception as e:
                st.error(f"❌ An error occurred while parsing the Excel file: {e}")
                st.info("Please ensure the uploaded Excel file contains the 'Blueprint' tab and 'Topic' tabs.")
                    
    elif not uploaded_file:
        st.info("Upload your Excel file and click 'Optimize & Generate' to see results here.")