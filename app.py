from flask import Flask, render_template, request, redirect, url_for, jsonify, flash, send_file, abort
from sqlalchemy.sql import func
import numpy as np
from PIL import Image
import os
import re
import uuid
import cv2
import time
from recsys.recsys import *
from extensions import db
from models import Content, Tag, content_tags

app = Flask(__name__)

basedir = os.path.abspath(os.path.dirname(__file__))
app.config['SQLALCHEMY_DATABASE_URI'] = (
    f'sqlite:///{os.path.join(basedir, "instance", "content.db")}'
)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['PREVIEW_FOLDER'] = 'static/uploads/preview'
app.config['SECRET_KEY'] = 'secretkey'

db.init_app(app)

ip = "127.0.0.1"
PREVIEW_SIZE = (200, 200)
GIF_DURATION = 5


# ---------- Хелперы иерархии тегов ----------

def natural_sort_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', str(s))]


def natural_sort_filter(iterable, attribute=None, reverse=False):
    def key(x):
        val = getattr(x, attribute) if attribute else x
        return natural_sort_key(val)
    return sorted(iterable, key=key, reverse=reverse)


def get_ancestor_tags(tag):
    """Список предков от корня к родителю (сам тег не входит)."""
    result = []
    current = tag.parent
    while current is not None:
        result.append(current)
        current = current.parent
    result.reverse()
    return result


def get_ancestor_ids(tag):
    return [t.id for t in get_ancestor_tags(tag)]


def get_descendant_tags(tag):
    result = []
    stack = list(tag.children)
    while stack:
        t = stack.pop()
        result.append(t)
        stack.extend(t.children)
    return result


def get_descendant_ids(tag):
    return [t.id for t in get_descendant_tags(tag)]


def flatten_tag_tree(tags):
    """Список (tag, depth) в порядке дерева, дети — natural sort."""
    by_parent = {}
    for t in tags:
        by_parent.setdefault(t.parent_id, []).append(t)
    for children in by_parent.values():
        children.sort(key=lambda t: natural_sort_key(t.name))

    result = []

    def walk(parent_id, depth):
        for t in by_parent.get(parent_id, []):
            result.append((t, depth))
            walk(t.id, depth + 1)

    walk(None, 0)
    return result


def get_leaf_tags(tags):
    """Оставляем только «листья»: теги, у которых в этом наборе нет потомков."""
    tag_ids = {t.id for t in tags}
    ancestors_in_set = set()
    for t in tags:
        for a in get_ancestor_tags(t):
            if a.id in tag_ids:
                ancestors_in_set.add(a.id)
    leaves = [t for t in tags if t.id not in ancestors_in_set]
    return sorted(leaves, key=lambda t: natural_sort_key(t.name))


def add_ancestors_to_content(content):
    """Добавляет контенту всех предков его тегов."""
    current_ids = {t.id for t in content.tags}
    to_add = []
    for tag in list(content.tags):
        for anc in get_ancestor_tags(tag):
            if anc.id not in current_ids:
                to_add.append(anc)
                current_ids.add(anc.id)
    for anc in to_add:
        content.tags.append(anc)


app.jinja_env.filters['natural_sort'] = natural_sort_filter
app.jinja_env.filters['leaves'] = get_leaf_tags


# ---------- Обработка медиа (без изменений) ----------

def create_image_preview(image_path, output_path):
    try:
        image = Image.open(image_path).convert("RGBA")
        image.thumbnail(PREVIEW_SIZE, Image.LANCZOS)
        preview = Image.new("RGBA", PREVIEW_SIZE, (0, 0, 0, 0))
        x_offset = (PREVIEW_SIZE[0] - image.width) // 2
        y_offset = (PREVIEW_SIZE[1] - image.height) // 2
        preview.paste(image, (x_offset, y_offset))
        preview.save(output_path, "PNG")
        print(f"Создано превью для {image_path}")
    except Exception as e:
        print(f"Ошибка обработки изображения {image_path}: {e}")


def create_video_preview(video_path, output_path):
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise Exception("Не удалось открыть видео")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0
        speed_factor = max(1, duration / GIF_DURATION)
        frame_interval = int(speed_factor)
        frames = []
        count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if count % frame_interval == 0:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
                frame = Image.fromarray(frame)
                frame.thumbnail(PREVIEW_SIZE, Image.LANCZOS)
                preview_frame = Image.new("RGBA", PREVIEW_SIZE, (0, 0, 0, 0))
                x_offset = (PREVIEW_SIZE[0] - frame.width) // 2
                y_offset = (PREVIEW_SIZE[1] - frame.height) // 2
                preview_frame.paste(frame, (x_offset, y_offset))
                frames.append(preview_frame)
            count += 1
        if frames:
            frames[0].save(output_path, save_all=True, append_images=frames[1:],
                           duration=42, loop=0)
            print(f"Создано превью для {video_path}")
        cap.release()
    except Exception as e:
        print(f"Ошибка обработки видео {video_path}: {e}")


def build_filter_query(tag_ids, mode):
    query = Content.query
    if not tag_ids:
        return query
    if mode == 'strict':
        subquery = (
            db.session.query(Content.id, func.count(Tag.id).label("match_count"))
            .select_from(Content)
            .join(content_tags, Content.id == content_tags.c.content_id)
            .join(Tag, Tag.id == content_tags.c.tag_id)
            .filter(Tag.id.in_(tag_ids))
            .group_by(Content.id)
            .having(func.count(Tag.id) == len(tag_ids))
            .subquery()
        )
        query = query.join(subquery, Content.id == subquery.c.id)
    elif mode == 'soft':
        subquery = (
            db.session.query(Content.id)
            .select_from(Content)
            .join(content_tags, Content.id == content_tags.c.content_id)
            .filter(content_tags.c.tag_id.in_(tag_ids))
            .distinct()
            .subquery()
        )
        query = query.join(subquery, Content.id == subquery.c.id)
    elif mode == 'exclude':
        excluded = (
            db.session.query(Content.id)
            .join(content_tags, Content.id == content_tags.c.content_id)
            .filter(content_tags.c.tag_id.in_(tag_ids))
            .distinct()
            .subquery()
        )
        query = query.filter(Content.id.notin_(excluded))
    return query


# ---------- Маршруты ----------

@app.route('/search')
def index():
    selected_tags = request.args.getlist('tags', type=int)
    page = request.args.get('page', 1, type=int)
    per_page = 20
    mode = request.args.get('mode', 'strict')

    main_query = build_filter_query(selected_tags, mode)
    total = main_query.count()
    pagination = main_query.order_by(Content.rating.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )
    contents = pagination.items

    all_tags = Tag.query.all()
    flat_tags = flatten_tag_tree(all_tags)
    tag_counts = {}
    for tag in all_tags:
        if tag.id in selected_tags:
            tag_counts[tag.id] = total
        else:
            new_query = build_filter_query(selected_tags + [tag.id], mode)
            tag_counts[tag.id] = new_query.count()

    return render_template(
        'index.html',
        contents=contents,
        pagination=pagination,
        flat_tags=flat_tags,
        selected_tags=[str(t) for t in selected_tags],
        mode=mode,
        tag_counts=tag_counts
    )


@app.route('/rate/<int:content_id>/<string:change>', methods=["POST"])
def rate(content_id, change):
    tag_evaluator.evaluate()
    content = Content.query.get_or_404(content_id)
    if change == 'up':
        content.rating += 1
    elif change == 'down':
        content.rating -= 1
    db.session.commit()
    return jsonify({"success": True, "new_rating": content.rating})


def get_sorted_tags_with_depth(sort_by='hierarchy'):
    all_tags = Tag.query.all()
    if sort_by == 'id':
        return [(t, 0) for t in sorted(all_tags, key=lambda t: t.id)]
    if sort_by == 'name':
        return [(t, 0) for t in sorted(all_tags, key=lambda t: natural_sort_key(t.name))]
    return flatten_tag_tree(all_tags)


@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        title = request.form['title']
        file = request.files['file']
        selected_tags = request.form.getlist('tags')

        if file:
            file_ext = file.filename.rsplit('.', 1)[-1]
            name_uuid = uuid.uuid4().hex
            unique_filename = f"{name_uuid}.{file_ext}"
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(file_path)

            file_type = ('image' if file_ext.lower() in
                         ['jpg', 'jpeg', 'png', 'webp', 'bmp', 'tiff', 'gif'] else 'video')

            new_content = Content(title=title, file_path=file_path, file_type=file_type)

            if file_type == 'image':
                output_file = os.path.join(app.config['PREVIEW_FOLDER'], f"{name_uuid}.png")
                create_image_preview(file_path, output_file)
            else:
                output_file = os.path.join(app.config['PREVIEW_FOLDER'], f"{name_uuid}.gif")
                create_video_preview(file_path, output_file)

            for tag_id in selected_tags:
                tag = Tag.query.get(tag_id)
                if tag:
                    new_content.tags.append(tag)
            add_ancestors_to_content(new_content)

            db.session.add(new_content)
            db.session.commit()
            return redirect(url_for('index'))

    sort_by = request.args.get('sort', 'hierarchy')
    tags = get_sorted_tags_with_depth(sort_by)
    return render_template('upload.html', tags=tags, sort_by=sort_by)


@app.route('/bulk-upload', methods=['GET', 'POST'])
def bulk_upload():
    if request.method == 'POST':
        files = request.files.getlist('files')
        selected_tags = request.form.getlist('tags')
        title_mode = request.form.get('title_mode', 'filename')
        title_prefix = request.form.get('title_prefix', '').strip()

        if not files or all(not f or not f.filename for f in files):
            flash('No files selected.', 'error')
            return redirect(url_for('bulk_upload'))

        image_exts = {'jpg', 'jpeg', 'png', 'webp', 'bmp', 'tiff', 'gif'}
        success_count = 0
        failed = []

        for file in files:
            if not file or not file.filename:
                continue
            try:
                if '.' not in file.filename:
                    raise ValueError("File has no extension")
                file_ext = file.filename.rsplit('.', 1)[-1].lower()
                name_uuid = uuid.uuid4().hex
                unique_filename = f"{name_uuid}.{file_ext}"
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
                file.save(file_path)

                original_name = file.filename.rsplit('.', 1)[0]
                if title_mode == 'prefix' and title_prefix:
                    title = f"{title_prefix} {original_name}"
                else:
                    title = original_name
                title = (title.strip() or "Untitled")[:100]

                file_type = 'image' if file_ext in image_exts else 'video'
                new_content = Content(title=title, file_path=file_path, file_type=file_type)

                if file_type == 'image':
                    output_file = os.path.join(app.config['PREVIEW_FOLDER'], f"{name_uuid}.png")
                    create_image_preview(file_path, output_file)
                else:
                    output_file = os.path.join(app.config['PREVIEW_FOLDER'], f"{name_uuid}.gif")
                    create_video_preview(file_path, output_file)

                for tag_id in selected_tags:
                    tag = Tag.query.get(tag_id)
                    if tag:
                        new_content.tags.append(tag)
                add_ancestors_to_content(new_content)

                db.session.add(new_content)
                success_count += 1
            except Exception as e:
                failed.append((file.filename, str(e)))

        db.session.commit()

        if success_count:
            flash(f'Successfully uploaded {success_count} file(s).', 'success')
        for fname, err in failed:
            flash(f'Failed to upload {fname}: {err}', 'error')
        return redirect(url_for('bulk_upload'))

    tags = get_sorted_tags_with_depth('hierarchy')
    return render_template('bulk_upload.html', tags=tags)


@app.route('/tags-manager', methods=['GET', 'POST'])
def manage_tags():
    if request.method == 'POST':
        tag_name = request.form.get('tag_name', '').strip()
        parent_id = request.form.get('parent_id', type=int)
        if tag_name:
            if Tag.query.filter_by(name=tag_name).first():
                flash('Tag name already exists!', 'error')
            else:
                new_tag = Tag(name=tag_name, parent_id=parent_id)
                db.session.add(new_tag)
                db.session.commit()
                flash('Tag created!', 'success')

    all_tags = Tag.query.all()
    flat_tags = flatten_tag_tree(all_tags)

    parent_exclusions = {}
    for t in all_tags:
        excl = {t.id}
        excl.update(get_descendant_ids(t))
        parent_exclusions[t.id] = excl

    return render_template(
        'tags.html',
        flat_tags=flat_tags,
        parent_exclusions=parent_exclusions
    )


@app.route('/edit_tags/<int:content_id>', methods=['POST'])
def edit_tags(content_id):
    content = Content.query.get_or_404(content_id)
    selected_ids = set(int(x) for x in request.form.getlist('tags'))
    current_ids = {t.id for t in content.tags}

    # Каскадное снятие: если снят родитель — снимаем и всех его потомков
    to_remove = current_ids - selected_ids
    for rid in to_remove:
        removed_tag = Tag.query.get(rid)
        if removed_tag:
            for did in get_descendant_ids(removed_tag):
                selected_ids.discard(did)

    new_tags = Tag.query.filter(Tag.id.in_(selected_ids)).all()
    content.tags = new_tags
    add_ancestors_to_content(content)
    db.session.commit()

    return {"success": True, "updated_tags": [tag.name for tag in get_leaf_tags(content.tags)]}


@app.route('/tags')
def get_tags():
    all_tags = Tag.query.all()
    flat = flatten_tag_tree(all_tags)
    tags_data = [
        {"id": t.id, "name": t.name, "depth": depth, "parent_id": t.parent_id}
        for t, depth in flat
    ]
    content_id = request.args.get("content_id")
    content_tags = []
    if content_id:
        content = Content.query.get(content_id)
        if content:
            content_tags = [tag.id for tag in content.tags]
    return {"tags": tags_data, "content_tags": content_tags}


@app.route('/edit_tag/<int:tag_id>', methods=['POST'])
def edit_tag(tag_id):
    tag = Tag.query.get_or_404(tag_id)
    new_name = request.form.get('new_tag_name', '').strip()
    new_parent_id = request.form.get('parent_id', type=int)

    if not new_name:
        flash('Tag name cannot be empty!', 'error')
        return redirect(url_for('manage_tags'))
    if new_name != tag.name and Tag.query.filter_by(name=new_name).first():
        flash('Tag name already exists!', 'error')
        return redirect(url_for('manage_tags'))

    if new_parent_id is not None:
        if new_parent_id == tag.id:
            flash('A tag cannot be its own parent!', 'error')
            return redirect(url_for('manage_tags'))
        if Tag.query.get(new_parent_id) is None:
            flash('Parent tag not found!', 'error')
            return redirect(url_for('manage_tags'))
        if new_parent_id in get_descendant_ids(tag):
            flash('Cannot set a descendant as parent (cycle)!', 'error')
            return redirect(url_for('manage_tags'))

    parent_changed = (tag.parent_id != new_parent_id)

    if not parent_changed:
        tag.name = new_name
        db.session.commit()
        flash('Tag updated successfully!', 'success')
        return redirect(url_for('manage_tags'))

    old_ancestor_ids = {t.id for t in get_ancestor_tags(tag)}

    tag.name = new_name
    tag.parent_id = new_parent_id
    db.session.commit()

    new_ancestors = get_ancestor_tags(tag)
    new_ancestor_ids = {t.id for t in new_ancestors}
    stale_ids = old_ancestor_ids - new_ancestor_ids

    affected_tag_ids = {tag.id} | set(get_descendant_ids(tag))
    affected_contents = Content.query.filter(
        Content.tags.any(Tag.id.in_(affected_tag_ids))
    ).all()

    for content in affected_contents:
        # Удаляем устаревших предков (тех, кто больше не предок ни для одного тега контента)
        for stale_id in stale_ids:
            stale_tag = Tag.query.get(stale_id)
            if not stale_tag or stale_tag not in content.tags:
                continue
            needed = False
            for ct in list(content.tags):
                if ct.id == stale_id:
                    continue
                if stale_id in {a.id for a in get_ancestor_tags(ct)}:
                    needed = True
                    break
            if not needed:
                content.tags.remove(stale_tag)
        # Добавляем новых предков
        for anc in new_ancestors:
            if anc not in content.tags:
                content.tags.append(anc)

    db.session.commit()
    flash('Tag updated successfully!', 'success')
    return redirect(url_for('manage_tags'))


@app.route('/delete_tag/<int:tag_id>', methods=['POST'])
def delete_tag(tag_id):
    tag = Tag.query.get_or_404(tag_id)
    action = request.form.get('action')
    has_children = len(tag.children) > 0

    if has_children and action not in ('cascade', 'promote'):
        flash('This tag has children. Please choose an action.', 'error')
        return redirect(url_for('manage_tags'))

    if action == 'cascade':
        to_delete = [tag] + get_descendant_tags(tag)
        for t in to_delete:
            for content in list(t.contents):
                content.tags.remove(t)
        for t in reversed(to_delete):
            db.session.delete(t)
        db.session.commit()
        flash(f'Deleted {len(to_delete)} tag(s) (cascade).', 'success')

    elif action == 'promote':
        parent = tag.parent
        for child in tag.children:
            child.parent = parent
        for content in list(tag.contents):
            content.tags.remove(tag)
        db.session.delete(tag)
        db.session.commit()
        flash('Tag deleted, children promoted.', 'success')

    else:
        for content in list(tag.contents):
            content.tags.remove(tag)
        db.session.delete(tag)
        db.session.commit()
        flash('Tag deleted.', 'success')

    return redirect(url_for('manage_tags'))


# ... Остальные маршруты (rate, delete_content, random_content, tag_stats,
#     edit_title, view_history, clear_history, sort_*, serve_upload) не изменяются.
#     Здесь они для полноты — код идентичен исходному.

@app.route('/delete_content/<int:content_id>')
def delete_content(content_id):
    content = Content.query.get_or_404(content_id)
    if os.path.exists(content.file_path):
        os.remove(content.file_path)
    db.session.delete(content)
    db.session.commit()
    return redirect(url_for('index'))


@app.route('/')
def random_content():
    tag_evaluator.evaluate()
    seed_id = request.args.get('seed', type=int)
    if seed_id:
        main_content = Content.query.get(seed_id)
        if not main_content:
            main_content = Content.query.order_by(func.random()).first()
    else:
        main_content = Content.query.order_by(func.random()).first()

    tag_evaluator.add_to_history(main_content.id)
    recommendations = tag_evaluator.get_recommendations_with_exploration(
        main_content, n=6, exploration_rate=0.2
    )
    for rec in recommendations:
        tag_evaluator.add_to_history(rec.id)

    tags = Tag.query.all()
    top_tags = tag_evaluator.get_top_tags(10)
    top_tags_with_names = []
    for tag_id, stats in top_tags:
        tag = Tag.query.get(tag_id)
        if tag:
            top_tags_with_names.append({'tag': tag, 'stats': stats})

    return render_template(
        'random.html',
        main_content=main_content,
        recommendations=recommendations,
        tags=tags,
        top_tags=top_tags_with_names,
        evaluator_stats={
            'last_update': tag_evaluator.last_calculation_time,
            'calls_until_update': tag_evaluator.recalculation_threshold - tag_evaluator.call_count,
            'history_size': len(tag_evaluator.get_recently_viewed())
        }
    )


@app.route('/tag-stats')
def tag_stats():
    tag_evaluator._recalculate_scores()
    stats_list = []
    for tag_id, stats in tag_evaluator.tag_scores.items():
        tag = Tag.query.get(tag_id)
        if tag:
            stats_list.append({'tag': tag, 'stats': stats})
    stats_list.sort(key=lambda x: x['stats']['score'], reverse=True)
    return render_template('tag_stats.html', stats_list=stats_list,
                           total_content=Content.query.count())


@app.route('/edit_title/<int:content_id>', methods=['POST'])
def edit_title(content_id):
    content = Content.query.get_or_404(content_id)
    new_title = request.form.get('new_title', '').strip()
    if new_title:
        content.title = new_title
        db.session.commit()
        return jsonify({"success": True, "new_title": content.title})
    return jsonify({"success": False}), 400


@app.route('/history')
def view_history():
    history_ids = tag_evaluator.get_recently_viewed()
    history_content = []
    for content_id in history_ids:
        content = Content.query.get(content_id)
        if content:
            history_content.append(content)
    return render_template('history.html', history=history_content,
                           history_count=len(history_content))


@app.route('/clear-history', methods=['POST'])
def clear_history():
    tag_evaluator.clear_history()
    flash('View history cleared!', 'success')
    return redirect(url_for('index'))


# ---------- Сортировка (без изменений) ----------
# sort_state, sort_page, sort_choose, sort_undo, sort_reset — код полностью
# идентичен исходному; копируйте из предыдущего файла без изменений.

@app.route('/static/uploads/<filename>')
def serve_upload(filename):
    upload_folder = os.path.join(app.root_path, 'static', 'uploads')
    filepath = os.path.join(upload_folder, filename)
    if not os.path.exists(filepath):
        abort(404)
    return send_file(filepath, conditional=True)

# ---------- Сортировка ----------

sort_state = None


@app.route('/sort')
def sort_page():
    global sort_state
    if sort_state is None or 'content_ids' not in sort_state:
        all_contents = Content.query.order_by(Content.rating.asc()).all()
        if len(all_contents) < 2:
            return "Not enough content to sort (need at least 2).", 400
        content_ids = [c.id for c in all_contents]
        processed = [False] * len(content_ids)
        sort_state = {
            'content_ids': content_ids,
            'processed': processed,
            'current_index': 0,
            'completed': 0,
            'history': []
        }

    ids = sort_state['content_ids']
    processed = sort_state['processed']
    current = sort_state['current_index']

    while current < len(ids) and processed[current]:
        current += 1
    if current >= len(ids) - 1:
        return render_template('sort.html',
                               state=sort_state,
                               finished=True,
                               left_item=None,
                               right_item=None)

    right_idx = current + 1
    while right_idx < len(ids) and processed[right_idx]:
        right_idx += 1
    if right_idx >= len(ids):
        return render_template('sort.html',
                               state=sort_state,
                               finished=True,
                               left_item=None,
                               right_item=None)

    left_item = Content.query.get(ids[current])
    right_item = Content.query.get(ids[right_idx])
    return render_template('sort.html',
                           state=sort_state,
                           finished=False,
                           left_item=left_item,
                           right_item=right_item)


@app.route('/sort/choose', methods=['POST'])
def sort_choose():
    global sort_state
    if sort_state is None:
        return redirect(url_for('sort_page'))

    winner_side = request.form.get('winner')
    if winner_side not in ('left', 'right'):
        return redirect(url_for('sort_page'))

    ids = sort_state['content_ids']
    processed = sort_state['processed']
    current = sort_state['current_index']

    left_idx = current
    while left_idx < len(ids) and processed[left_idx]:
        left_idx += 1
    right_idx = left_idx + 1
    while right_idx < len(ids) and processed[right_idx]:
        right_idx += 1

    if right_idx >= len(ids):
        return redirect(url_for('sort_page'))

    left_id = ids[left_idx]
    right_id = ids[right_idx]
    left = Content.query.get(left_id)
    right = Content.query.get(right_id)

    snapshot = {
        'content_ids': list(ids),
        'processed': list(processed),
        'current_index': sort_state['current_index'],
        'completed': sort_state['completed'],
        'changed_id': None,
        'old_rating': None
    }

    if winner_side == 'left':
        if left.rating <= right.rating:
            snapshot['changed_id'] = left.id
            snapshot['old_rating'] = left.rating
            left.rating = right.rating + 1
            db.session.commit()
        items = []
        for i, cid in enumerate(ids):
            rating = Content.query.get(cid).rating
            items.append((cid, rating, processed[i]))
        items.sort(key=lambda x: x[1])
        new_ids = [item[0] for item in items]
        new_processed = [item[2] for item in items]

        new_left_pos = new_ids.index(left.id)
        next_unprocessed = None
        for i in range(new_left_pos + 1, len(new_ids)):
            if not new_processed[i]:
                next_unprocessed = i
                break

        if next_unprocessed is not None:
            sort_state['current_index'] = new_left_pos
        else:
            new_processed[new_left_pos] = True
            next_start = None
            for i in range(new_left_pos + 1, len(new_ids)):
                if not new_processed[i]:
                    next_start = i
                    break
            if next_start is None:
                sort_state['current_index'] = len(new_ids)
            else:
                sort_state['current_index'] = next_start

        sort_state['content_ids'] = new_ids
        sort_state['processed'] = new_processed

    else:
        if right.rating <= left.rating:
            snapshot['changed_id'] = right.id
            snapshot['old_rating'] = right.rating
            right.rating = left.rating + 1
            db.session.commit()
        processed[left_idx] = True
        items = []
        for i, cid in enumerate(ids):
            rating = Content.query.get(cid).rating
            items.append((cid, rating, processed[i]))
        items.sort(key=lambda x: x[1])
        new_ids = [item[0] for item in items]
        new_processed = [item[2] for item in items]

        new_right_pos = new_ids.index(right.id)
        next_unprocessed = None
        for i in range(new_right_pos + 1, len(new_ids)):
            if not new_processed[i]:
                next_unprocessed = i
                break

        if next_unprocessed is not None:
            sort_state['current_index'] = new_right_pos
        else:
            new_processed[new_right_pos] = True
            next_start = None
            for i in range(new_right_pos + 1, len(new_ids)):
                if not new_processed[i]:
                    next_start = i
                    break
            if next_start is None:
                sort_state['current_index'] = len(new_ids)
            else:
                sort_state['current_index'] = next_start

        sort_state['content_ids'] = new_ids
        sort_state['processed'] = new_processed

    sort_state['completed'] += 1
    sort_state['history'].append(snapshot)

    return redirect(url_for('sort_page'))


@app.route('/sort/undo', methods=['POST'])
def sort_undo():
    global sort_state
    if sort_state is None or not sort_state.get('history'):
        return redirect(url_for('sort_page'))

    snapshot = sort_state['history'].pop()
    sort_state['content_ids'] = snapshot['content_ids']
    sort_state['processed'] = snapshot['processed']
    sort_state['current_index'] = snapshot['current_index']
    sort_state['completed'] = snapshot['completed']

    if snapshot['changed_id'] is not None:
        content = Content.query.get(snapshot['changed_id'])
        if content:
            content.rating = snapshot['old_rating']
            db.session.commit()

    return redirect(url_for('sort_page'))


@app.route('/sort/reset', methods=['POST'])
def sort_reset():
    global sort_state
    sort_state = None
    return redirect(url_for('sort_page'))

if __name__ == '__main__':
    tag_evaluator = TagEvaluator(app, db, recalculation_threshold=1000)
    app.run(debug=True, host=ip)
