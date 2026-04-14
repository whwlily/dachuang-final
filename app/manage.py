from datetime import datetime
import json

from flask import Blueprint, flash, redirect, render_template, request, url_for
from sqlalchemy import or_
from sqlalchemy.exc import IntegrityError

from .database import Case, db


manage_bp = Blueprint('manage', __name__)


@manage_bp.route('/manage')
def manage():
    page = request.args.get('page', 1, type=int)
    per_page = 5
    keyword = request.args.get('keyword', '').strip()
    sort_type = request.args.get('sort', '').strip()
    status_type = request.args.get('status', '').strip()
    order_type = request.args.get('order', '').strip() or 'newest'
    edit_id = request.args.get('edit_id', type=int)

    query = get_search_query(keyword, sort_type, status_type)
    pagination = get_paginated_cases(query, page, per_page, order_type)
    cases = pagination.items

    total_count = Case.query.count()
    filtered_count = query.count()
    predicted_count = Case.query.filter(Case.predict_result.isnot(None), Case.predict_result != '').count()
    graphed_count = Case.query.filter(Case.graph_result.isnot(None), Case.graph_result != '').count()
    actual_count = Case.query.filter(Case.actual_result.isnot(None), Case.actual_result != '').count()
    editing_case = Case.query.get(edit_id) if edit_id else None

    return render_template(
        'manage.html',
        cases=cases,
        pagination=pagination,
        keyword=keyword,
        selected_sort=sort_type,
        selected_status=status_type,
        selected_order=order_type,
        total_count=total_count,
        filtered_count=filtered_count,
        predicted_count=predicted_count,
        graphed_count=graphed_count,
        actual_count=actual_count,
        editing_case=editing_case,
    )


@manage_bp.route('/manage/update/<int:case_id>', methods=['POST'])
def update_case(case_id):
    case = Case.query.get_or_404(case_id)

    try:
        content = (request.form.get('content') or '').strip()
        actual_result = (request.form.get('actual_result') or '').strip()
        fallback_name = _build_case_name_from_content(content)
        rebuild_graph = request.form.get('rebuild_graph') == '1'
        rebuild_prediction = request.form.get('rebuild_prediction') == '1'
        keep_query = _collect_return_query_params()

        case.name = _make_unique_case_name((request.form.get('name') or '').strip() or fallback_name, case_id=case.id)
        case.sort = ((request.form.get('sort') or '').strip() or '其他')[:10]
        case.content = content
        case.actual_result = actual_result
        case.result = actual_result

        if content and (rebuild_graph or rebuild_prediction):
            from settings import settings
            from .api import analyze_case_with_api, extract_entities_relations, predict_judgement_with_api

            analysis_result = None
            if len(content) > 50 and settings.DEEPSEEK_API_KEY:
                analysis_result = analyze_case_with_api(content)

            if analysis_result:
                case.sort = analysis_result.get('sort', case.sort)
                case.summary = analysis_result.get('summary', '')
                case.keywords = json.dumps(analysis_result.get('keywords', []), ensure_ascii=False)
                case.court = (analysis_result.get('court') or '')[:50]
                case.law = json.dumps(analysis_result.get('laws', []), ensure_ascii=False)
                persons = analysis_result.get('persons', [])
                case.person = json.dumps(persons if isinstance(persons, list) else [], ensure_ascii=False)
                case.incident = analysis_result.get('dispute', '')
                case.location = (analysis_result.get('location') or '')[:100]
            else:
                persons = []

            if rebuild_graph:
                hints = {
                    "persons": persons if isinstance(persons, list) else [],
                    "incident": analysis_result.get('dispute', '') if analysis_result else '',
                    "location": analysis_result.get('location', '') if analysis_result else '',
                    "time": ""
                }
                extract_result = extract_entities_relations(content, hints=hints)
                if extract_result:
                    graph = extract_result.get('graph', {"nodes": [], "links": []})
                    persons_from_extract = extract_result.get('persons')
                    if isinstance(persons_from_extract, list) and persons_from_extract:
                        case.person = json.dumps(persons_from_extract, ensure_ascii=False)
                    case.graph_result = json.dumps(
                        {
                            "graph": graph,
                            "raw": extract_result.get("raw", {}),
                            "meta": extract_result.get("meta", {})
                        },
                        ensure_ascii=False
                    )

            if rebuild_prediction:
                prediction_result = predict_judgement_with_api(
                    content=content,
                    case_type=case.sort or '其他',
                    prompt_template=case.predict_prompt_template or None,
                    method=case.predict_method or 'official_step'
                )
                case.predict_result = prediction_result.get('prediction', '')
                case.predict_method = prediction_result.get('method', case.predict_method or 'official_step')
                case.predict_prompt_template = prediction_result.get(
                    'used_prompt_template',
                    case.predict_prompt_template or ''
                )

        db.session.commit()
        refreshed = []
        if rebuild_graph:
            refreshed.append('图谱')
        if rebuild_prediction:
            refreshed.append('预测')
        suffix = f" 并已重建{'、'.join(refreshed)}。" if refreshed else '。'
        flash(f'案件《{case.name}》已更新{suffix}', 'success')
    except IntegrityError as exc:
        db.session.rollback()
        flash(f'保存失败：{str(exc.orig)}', 'error')
    except Exception as exc:
        db.session.rollback()
        flash(f'保存失败：{exc}', 'error')

    return redirect(url_for('manage.manage', **keep_query))


@manage_bp.route('/manage/batch-delete', methods=['POST'])
def batch_delete_cases():
    case_ids = request.form.getlist('case_ids')
    keep_query = _collect_return_query_params()

    if not case_ids:
        flash('请先选择要删除的案件。', 'error')
        return redirect(url_for('manage.manage', **keep_query))

    try:
        valid_ids = [int(case_id) for case_id in case_ids if str(case_id).isdigit()]
        if not valid_ids:
            flash('未识别到有效案件。', 'error')
            return redirect(url_for('manage.manage', **keep_query))

        deleted_count = Case.query.filter(Case.id.in_(valid_ids)).delete(synchronize_session=False)
        db.session.commit()
        flash(f'已批量删除 {deleted_count} 条案件。', 'success')
        return redirect(url_for('manage.manage', **keep_query))
    except Exception as exc:
        db.session.rollback()
        flash(f'批量删除失败：{exc}', 'error')
        return redirect(url_for('manage.manage', **keep_query))


@manage_bp.route('/delete/<int:case_id>', methods=['POST'])
def delete_case(case_id):
    keep_query = _collect_return_query_params()
    try:
        case = Case.query.get_or_404(case_id)
        case_name = case.name
        db.session.delete(case)
        db.session.commit()
        flash(f'案件《{case_name}》已删除。', 'success')
        return redirect(url_for('manage.manage', **keep_query))
    except Exception as exc:
        db.session.rollback()
        flash(f'删除失败：{exc}', 'error')
        return f"删除失败: {str(exc)}", 500


def _build_case_name_from_content(content: str):
    first_line = (content or '').strip().split('\n')[0].strip()
    if not first_line:
        first_line = f"未命名案件_{datetime.now().strftime('%Y%m%d%H%M%S')}"
    return first_line[:35]


def _make_unique_case_name(candidate_name: str, case_id: int = None):
    candidate_name = (candidate_name or '').strip()[:50]
    if not candidate_name:
        candidate_name = _build_case_name_from_content('')

    existing = Case.query.filter(Case.name == candidate_name)
    if case_id:
        existing = existing.filter(Case.id != case_id)
    if existing.first() is None:
        return candidate_name

    base = candidate_name[:40]
    index = 2
    while True:
        new_name = f"{base}_{index}"[:50]
        duplicate = Case.query.filter(Case.name == new_name)
        if case_id:
            duplicate = duplicate.filter(Case.id != case_id)
        if duplicate.first() is None:
            return new_name
        index += 1


def _collect_return_query_params():
    return {
        "page": request.form.get('return_page', request.args.get('page', 1, type=int), type=int),
        "keyword": request.form.get('return_keyword', request.args.get('keyword', '')),
        "sort": request.form.get('return_sort', request.args.get('sort', '')),
        "status": request.form.get('return_status', request.args.get('status', '')),
        "order": request.form.get('return_order', request.args.get('order', 'newest')),
    }


def get_search_query(keyword=None, sort_type=None, status_type=None):
    query = Case.query

    if keyword:
        query = query.filter(
            or_(
                Case.name.like(f'%{keyword}%'),
                Case.content.like(f'%{keyword}%'),
                Case.keywords.like(f'%{keyword}%')
            )
        )

    if sort_type:
        query = query.filter(Case.sort == sort_type)

    if status_type == 'has_actual':
        query = query.filter(Case.actual_result.isnot(None), Case.actual_result != '')
    elif status_type == 'no_actual':
        query = query.filter(or_(Case.actual_result.is_(None), Case.actual_result == ''))
    elif status_type == 'has_graph':
        query = query.filter(Case.graph_result.isnot(None), Case.graph_result != '')
    elif status_type == 'no_graph':
        query = query.filter(or_(Case.graph_result.is_(None), Case.graph_result == ''))
    elif status_type == 'has_predict':
        query = query.filter(Case.predict_result.isnot(None), Case.predict_result != '')
    elif status_type == 'no_predict':
        query = query.filter(or_(Case.predict_result.is_(None), Case.predict_result == ''))

    return query


def get_paginated_cases(query, page=1, per_page=5, order_type='newest'):
    if order_type == 'oldest':
        query = query.order_by(Case.id.asc())
    elif order_type == 'name_asc':
        query = query.order_by(Case.name.asc())
    elif order_type == 'name_desc':
        query = query.order_by(Case.name.desc())
    else:
        query = query.order_by(Case.id.desc())

    return query.paginate(
        page=page,
        per_page=per_page,
        error_out=False
    )