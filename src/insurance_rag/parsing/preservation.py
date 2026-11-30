"""Geometry and native-text preservation. Never reads benchmark annotations."""
import collections, hashlib, json, re
from pathlib import Path

VERSION = 2
DEFAULTS = {"rule_width": 1.0, "table_match_iou": .95,
            "native_margin": 2.0, "continuation_edge": .72,
            "continuation_top": .23, "expansion_tokens": 4096,
            "expansion_hops": 2, "note_gap": 12.0,
            "nested_table_overlap": .5, "missing_table_iou": .1, "minimum_text_retention": .95,
            "native_table_overlap": .8, "note_overlap": .8, "continuation_width_tolerance": .04}

def validated_options(options=None):
    options=options or {}
    unknown=set(options)-set(DEFAULTS)
    if unknown:raise ValueError("Unknown preservation settings: "+", ".join(sorted(unknown)))
    result={**DEFAULTS,**options}
    for name,value in result.items():
        if not isinstance(value,(int,float)) or isinstance(value,bool) or value<=0:
            raise ValueError(name+" must be a positive number")
        if name not in ("rule_width","native_margin","note_gap","expansion_tokens","expansion_hops") and value>1:
            raise ValueError(name+" must be at most 1")
    for name in ("expansion_tokens","expansion_hops"):
        if not isinstance(result[name],int):raise ValueError(name+" must be an integer")
    return result

def lexical(text):
    """Split alphanumerics consistently; retain signs, decimal points and punctuation."""
    return re.findall(r"[^\W\d_]+|\d+|[^\w\s]", text.casefold(), re.UNICODE)

def counts(text):
    return collections.Counter(lexical(text))

def intersection(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))

def area(a):
    return max(0, a[2]-a[0])*max(0, a[3]-a[1])

def iou(a, b):
    v = intersection(a, b)
    return v / max(1, area(a)+area(b)-v)

def region(item, doc):
    if not getattr(item,"prov",None):
        for child in getattr(item,"children",[]):
            found=region(child.resolve(doc),doc)
            if found:return found
        return None
    p = item.prov[0]
    b = p.bbox.to_top_left_origin(doc.pages[p.page_no].size.height)
    return p.page_no, [b.l, b.t, b.r, b.b]

def numbered_level(text):
    if re.match(r"^(?:appendix|annex|chapter|part)\s+(?:\d+|[IVXLCDM]+)\b",text,re.I):
        return 1
    if re.match(r"^[A-Z][.)]\s+", text):
        return 1
    match = re.match(r"^(\d+(?:\.\d+)*)(?:[.)]|\s)\s*\D", text)
    return len(match[1].split("."))+1 if match else None

def assign_headings(doc):
    """Numbered hierarchy plus consecutive heading nesting; ownership remains unverified."""
    from docling_core.types.doc import ContentLayer
    stack, result, numbered, previous_heading = [], {}, 1, False
    for item, _ in doc.iterate_items(traverse_pictures=True, included_content_layers=set(ContentLayer)):
        if item.label.value in ("title", "section_header"):
            explicit = numbered_level(item.text)
            if explicit is not None:
                level = explicit
                numbered = level
                reason = "explicit_numbering"
            else:
                level = stack[-1]["level"]+1 if previous_heading and stack else numbered+1
                reason = "consecutive_heading" if previous_heading else "unnumbered_section_candidate"
            while stack and stack[-1]["level"] >= level:
                stack.pop()
            stack.append({"ref": item.self_ref, "text": item.text, "level": level, "basis": reason, "status": "unverified", "must_not_use_as_product_filter": True})
            previous_heading = True
        elif item.content_layer.value == "body":
            previous_heading = False
        result[item.self_ref] = [dict(h) for h in stack]
    return result

def ruled_data(table):
    """Use actual ruling boundaries, including full-width merged cells."""
    from docling_core.types.doc import TableData, TableCell, BoundingBox, CoordOrigin
    cells = sorted(set(c for row in table.rows for c in row.cells if c is not None))
    xs = sorted({round(c[k], 3) for c in cells for k in (0, 2)})
    ys = sorted({round(c[k], 3) for c in cells for k in (1, 3)})
    rows = table.extract()
    text_by_box = {tuple(box): (rows[ri][ci] or "") for ri, row in enumerate(table.rows)
                   for ci, box in enumerate(row.cells) if box is not None}
    output = []
    for box in cells:
        c0, c1 = xs.index(round(box[0], 3)), xs.index(round(box[2], 3))
        r0, r1 = ys.index(round(box[1], 3)), ys.index(round(box[3], 3))
        output.append(TableCell(text=text_by_box[box], row_span=r1-r0, col_span=c1-c0,
            start_row_offset_idx=r0, end_row_offset_idx=r1,
            start_col_offset_idx=c0, end_col_offset_idx=c1,
            bbox=BoundingBox(l=box[0], t=box[1], r=box[2], b=box[3], coord_origin=CoordOrigin.TOPLEFT),
            column_header=r0 == 0))
    return TableData(num_rows=len(ys)-1, num_cols=len(xs)-1, table_cells=output)

def repair_document(doc, source, options=None):
    import pdfplumber
    from docling_core.types.doc import ProvenanceItem, BoundingBox, CoordOrigin, DocItemLabel, ContentLayer
    opts = validated_options(options)
    audit = {"version": VERSION, "options": opts, "gold_annotations_consumed": False,
             "table_repairs": [], "native_supplements": [], "list_markers": []}
    for item in doc.texts:
        marker = getattr(item, "marker", "")
        if marker and not item.text.lstrip().startswith(marker):
            before = item.text
            audit["list_markers"].append({"ref": item.self_ref, "marker": marker, "original_text": before})
    with pdfplumber.open(source) as pdf:
        for page in pdf.pages:
            filtered = page.filter(lambda obj: obj.get("object_type") != "rect"
                                   or min(obj.get("width", 0), obj.get("height", 0)) <= opts["rule_width"])
            for candidate in filtered.find_tables():
                data = ruled_data(candidate)
                # Reject empty separator columns and nested sub-tables.
                occupied = {c.start_col_offset_idx for c in data.table_cells if c.text.strip()}
                if data.num_cols < 2 or len(occupied) != data.num_cols:
                    continue
                matches = [(iou(candidate.bbox, box), item, box) for item in doc.tables
                           if (reg := region(item, doc)) and reg[0] == page.page_number
                           for box in [reg[1]]]
                overlap, item, box = max(matches, key=lambda v: v[0], default=(0, None, None))
                nested = any(intersection(candidate.bbox, b)/max(1,area(candidate.bbox)) > opts["nested_table_overlap"] for _, _, b in matches)
                reason = None
                if not nested and overlap < opts["missing_table_iou"]:
                    reason = "ruled_table_missing_from_layout"
                elif overlap >= opts["table_match_iou"] and data.num_rows == item.data.num_rows and data.num_cols < item.data.num_cols:
                    old = counts(" ".join(c.text for c in item.data.table_cells))
                    new = counts(" ".join(c.text for c in data.table_cells))
                    retained = sum((old & new).values()) / max(1, sum(old.values()))
                    missing_numbers = {k:v for k,v in (old-new).items() if k.isdigit()}
                    if retained >= opts["minimum_text_retention"] and not missing_numbers:
                        reason = "ruling_boundaries_resolve_spurious_columns"
                if not reason:
                    continue
                before = item.data.model_dump(mode="json") if reason.startswith("ruling_") else None
                if before is None:
                    b = candidate.bbox
                    item = doc.add_table(data=data, prov=ProvenanceItem(page_no=page.page_number,
                        bbox=BoundingBox(l=b[0], t=b[1], r=b[2], b=b[3], coord_origin=CoordOrigin.TOPLEFT), charspan=(0,0)))
                    # Place new root item next to its source location; leave original elements intact.
                    added = doc.body.children.pop()
                    position = len(doc.body.children)
                    for idx, ref in enumerate(doc.body.children):
                        target = ref.resolve(doc)
                        loc = region(target, doc)
                        if loc and (loc[0], loc[1][1]) > (page.page_number, b[1]):
                            position = idx
                            break
                    doc.body.children.insert(position, added)
                else:
                    item.data = data
                audit["table_repairs"].append({"ref": item.self_ref, "page": page.page_number,
                    "bbox": list(candidate.bbox), "reason": reason, "original_data": before,
                    "shape": [data.num_rows, data.num_cols], "source": "pdfplumber_native_ruled_cells",
                    "header_status": "first_row_candidate_unverified"})
            # Recover individual native lines whose words are missing in their local parse region.
            # Do not replace model cells with unrelated text or infer a cell assignment.
            originals = [it for it in [*doc.texts, *doc.tables] if any(p.page_no == page.page_number for p in it.prov)]
            spans = []
            for it in originals:
                if it.label.value == "table":
                    for cell in it.data.table_cells:
                        if cell.bbox:
                            b = cell.bbox.to_top_left_origin(page.height)
                            spans.append(([b.l,b.t,b.r,b.b], cell.text))
                else:
                    loc = region(it, doc)
                    if loc: spans.append((loc[1], (getattr(it,"marker","")+" "+it.text).strip()))
            for line in page.extract_text_lines(layout=False):
                b = [line["x0"],line["top"],line["x1"],line["bottom"]]
                pad = opts["native_margin"]
                expanded = [b[0]-pad,b[1]-pad,b[2]+pad,b[3]+pad]
                nearby = " ".join(text for box,text in spans if intersection(expanded,box)>0)
                missing = counts(line["text"]) - counts(nearby)
                words_missing = {k:v for k,v in missing.items() if any(c.isalnum() for c in k)}
                if not words_missing:
                    continue
                item = doc.add_text(label=DocItemLabel.TEXT, text=line["text"],
                    prov=ProvenanceItem(page_no=page.page_number,
                        bbox=BoundingBox(l=b[0],t=b[1],r=b[2],b=b[3],coord_origin=CoordOrigin.TOPLEFT),
                        charspan=(0,len(line["text"]))))
                added = doc.body.children.pop()
                position = len(doc.body.children)
                for idx, ref in enumerate(doc.body.children):
                    loc = region(ref.resolve(doc),doc)
                    if loc and (loc[0],loc[1][1]) > (page.page_number,b[1]):
                        position=idx;break
                doc.body.children.insert(position,added)
                candidates = [t.self_ref for t in doc.tables if (loc:=region(t,doc))
                              and loc[0]==page.page_number and intersection(b,loc[1])/max(1,area(b))>opts["native_table_overlap"]]
                audit["native_supplements"].append({"ref":item.self_ref,"page":page.page_number,
                    "bbox":b,"text":line["text"],"missing_local_tokens":words_missing,
                    "table_candidates":candidates,"cell_assignment":"unverified","source":"native_pdf_line"})
            recover_page_deficits(doc,page,audit,opts)
    return audit

def build_context_graph(elements, tables, heights, options=None):
    """Bounded evidence relationships; edges are candidates, never physical table merges."""
    opts=validated_options(options)
    edges=[]
    by_ref={e["ref"]:e for e in elements}
    table_map={t["ref"]:t for t in tables}
    body=[e for e in elements if e.get("content_layer")=="body"]
    def add(a,b,kind):
        if a!=b: edges.append({"source":a,"target":b,"kind":kind,"status":"structural_candidate_unverified"})
    for e in body:
        for h in e["heading_candidates"]:add(e["ref"],h["ref"],"heading")
    def box(element):
        p=element["provenance"][0]
        b=p["bbox"]
        return p["page_no"], [b["l"],b["t"],b["r"],b["b"]] if b["coord_origin"]=="TOPLEFT" else [b["l"],heights[p["page_no"]]-b["t"],b["r"],heights[p["page_no"]]-b["b"]]
    def near_previous_note(previous,current):
        if current["label"]!="text" or not current["provenance"] or not previous["provenance"]:return False
        pp,pb=box(previous);cp,cb=box(current)
        gap=cb[1]-pb[3]
        overlap=max(0,min(pb[2],cb[2])-max(pb[0],cb[0]))/max(1,min(pb[2]-pb[0],cb[2]-cb[0]))
        return pp==cp and 0<=gap<=opts["note_gap"] and overlap>=opts["note_overlap"]
    previous=None
    pending=[]
    for e in body:
        if e["label"] in ("title","section_header"):
            pending=[]
            previous=None
        elif e["label"]=="table":
            for p in pending:add(e["ref"],p["ref"],"preceding_section_text")
            previous=e
            pending=[]
        else:
            if previous and (re.match(r"^\s*(?:[*†‡]|note\b|provided\b)",e["text"],re.I) or near_previous_note(previous,e)):
                add(previous["ref"],e["ref"],"following_note")
                add(e["ref"],previous["ref"],"note_table")
            else:
                pending.append(e)
    # Use source positions, not parser traversal order, for cross-page adjacency.
    positioned=[]
    for t in tables:
        for reg in t["regions"]:positioned.append((reg["page"],reg["bbox"][1],t,reg["bbox"]))
    positioned.sort(key=lambda z:(z[0],z[1]))
    for left,right in zip(positioned,positioned[1:]):
        lp,_,lt,lb=left;rp,_,rt,rb=right
        if rp!=lp+1 or lt["shape"][1]!=rt["shape"][1]:continue
        if lb[3]<heights[lp]*opts["continuation_edge"] or rb[1]>heights[rp]*opts["continuation_top"]:continue
        width=max(1,lb[2]-lb[0])
        if max(abs(lb[0]-rb[0]),abs(lb[2]-rb[2]))/width>opts["continuation_width_tolerance"]:continue
        intervening=False
        for e in body:
            if e["label"] not in ("title","section_header"):continue
            for p in e["provenance"]:
                b=p["bbox"]
                top=b["t"] if b["coord_origin"]=="TOPLEFT" else heights[p["page_no"]]-b["t"]
                if (lp,lb[3])<(p["page_no"],top)<(rp,rb[1]):intervening=True
        # A fresh spanning caption indicates a separate table.
        caption=any(c["start_row_offset_idx"]==0 and c["end_col_offset_idx"]-c["start_col_offset_idx"]==rt["shape"][1]
                    and any(ch.isalpha() for ch in c["text"]) for c in rt["raw_cells"])
        if not intervening and not caption:
            add(lt["ref"],rt["ref"],"cross_page_table")
            add(rt["ref"],lt["ref"],"cross_page_table")
    return {"version":VERSION,"edges":list({(e["source"],e["target"],e["kind"]):e for e in edges}.values()),
            "options":opts,"scope_status":"unverified","physical_table_merges":0}

def expand_refs(seeds, graph, by_ref, tokenizer, max_tokens, hops=2):
    neighbors=collections.defaultdict(list)
    for edge in graph["edges"]:neighbors[edge["source"]].append(edge["target"])
    selected=list(dict.fromkeys(r for r in seeds if r in by_ref))
    frontier=list(selected)
    for _ in range(hops):
        found=[]
        for r in frontier:
            for other in neighbors[r]:
                if other not in selected:
                    selected.append(other);found.append(other)
        frontier=found
    retained=[];deferred=[]
    for ref in selected:
        candidate="\n\n".join(by_ref[r]["text"] for r in retained+[ref])
        if len(tokenizer.encode(candidate,add_special_tokens=True))<=max_tokens:retained.append(ref)
        else:deferred.append(ref)
    text="\n\n".join(by_ref[r]["text"] for r in retained)
    return retained,text,deferred

def split_text(text, tokenizer, budget):
    """Split source substrings to a hard tokenizer budget, without dropping characters."""
    if budget is None:
        return [text]
    if budget <= len(tokenizer.encode("",add_special_tokens=True)):
        raise ValueError("Chunk budget must allow content plus special tokens")
    output=[]
    while text:
        if len(tokenizer.encode(text,add_special_tokens=True))<=budget:
            output.append(text);break
        lo,hi=1,len(text)
        while lo<hi:
            mid=(lo+hi+1)//2
            if len(tokenizer.encode(text[:mid],add_special_tokens=True))<=budget:lo=mid
            else:hi=mid-1
        cut=lo
        boundary=text.rfind(" ",0,cut)
        if boundary>cut//2:cut=boundary+1
        piece=text[:cut]
        # Token counts need not be strictly monotone for BPE; verify the actual piece.
        while piece and len(tokenizer.encode(piece,add_special_tokens=True))>budget:
            cut-=1;piece=text[:cut]
        if not piece:raise ValueError("One source character exceeds the token budget")
        output.append(piece);text=text[cut:]
    return output


# Version 2: source-text and table-row coverage, independent of layout labels.
def normalized_text(value):
    return re.sub(r"\s+", " ", value or "").strip()


def _hash_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _covered_intervals(length, intervals):
    end = 0
    for start, stop in sorted(intervals):
        if start > end:
            return False
        end = max(end, stop)
    return end >= length


def text_coverage(elements, records):
    """References alone are never coverage; verify exact source text or source slices."""
    details = []
    for element in elements:
        text = element.get("text", "")
        if element.get("content_layer") != "body" or element.get("label") == "table" or not text.strip():
            continue
        eligible = [c for c in records if element["ref"] in c.get("element_refs", [])]
        complete = any(normalized_text(text) in normalized_text(c.get("text", "")) for c in eligible)
        intervals = []
        invalid = 0
        for chunk in eligible:
            for span in chunk.get("source_text_spans", []):
                if span.get("ref") != element["ref"]:
                    continue
                start, stop = span["start"], span["end"]
                valid = (0 <= start < stop <= len(text)
                         and span.get("source_sha256") == _hash_text(text)
                         and span.get("text") == text[start:stop]
                         and span["text"] in chunk.get("text", ""))
                if valid:
                    intervals.append((start, stop))
                else:
                    invalid += 1
        details.append({"ref": element["ref"], "complete_in_one_chunk": complete,
                        "covered_by_verified_slices": _covered_intervals(len(text), intervals),
                        "covered": (complete or _covered_intervals(len(text), intervals)) and invalid == 0,
                        "invalid_source_spans": invalid})
    return {"elements_checked": len(details), "uncovered_refs": [d["ref"] for d in details if not d["covered"]],
            "invalid_source_spans": sum(d["invalid_source_spans"] for d in details), "details": details}


def _chunk_record(element, text, strategy, budget, tokenizer):
    pages = sorted({p["page_no"] for p in element.get("provenance", [])})
    tokens = len(tokenizer.encode(text, add_special_tokens=True))
    return {"strategy": strategy, "text": text, "contextualized_text": text,
            "element_refs": [element["ref"]], "element_ids": [element["id"]],
            "context_refs": [element["ref"]], "body_pages": pages, "context_pages": pages,
            "headings": [], "heading_candidates": list(element.get("heading_candidates", [])),
            "scope_status": "unverified", "scope_validation_required": True,
            "tokens_with_special_tokens": tokens, "budget": budget,
            "fits_budget": budget is None or tokens <= budget,
            "provenance_resolved": bool(element.get("provenance")),
            "provenance": element.get("provenance", []), "release_state": "review_required",
            "native_recovery_candidates": [element["native_recovery"]] if element.get("native_recovery") else [],
            "metadata": {}}


def complete_text_coverage(records, elements, tokenizer, budget, strategy):
    missing = set(text_coverage(elements, records)["uncovered_refs"])
    for element in elements:
        if element["ref"] not in missing:
            continue
        source = element["text"]
        offset = 0
        for piece in split_text(source, tokenizer, budget):
            record = _chunk_record(element, piece, strategy, budget, tokenizer)
            record["metadata"]["preservation_fallback"] = "verified_source_text_slice"
            record["source_text_spans"] = [{"ref": element["ref"], "start": offset, "end": offset + len(piece),
                                           "source_sha256": _hash_text(source), "text": piece}]
            records.append(record)
            offset += len(piece)
    return records


def table_row_texts(table):
    """Keep literal cells and order; cell spans remain in structured metadata."""
    return [" | ".join(c["text"] for c in sorted(table["raw_cells"],
                       key=lambda c: (c["start_col_offset_idx"], c["end_col_offset_idx"]))
                       if c["start_row_offset_idx"] <= row < c["end_row_offset_idx"])
            for row in range(table["shape"][0])]


def leading_context_rows(table):
    """Conservative candidates, not semantic header validation or product knowledge."""
    total, columns = table["shape"]
    if total <= 1 or columns <= 1:
        return [], "no_distinct_header_band"
    marked = {c["start_row_offset_idx"] for c in table["raw_cells"] if c.get("column_header")}
    stop = 0
    while stop in marked and stop < total:
        stop += 1
    def signature(row):
        cells = [c for c in table["raw_cells"] if c["start_row_offset_idx"] == row
                 and c["start_col_offset_idx"] > 0]
        if len(cells) < columns - 1 or any(c["end_col_offset_idx"] - c["start_col_offset_idx"] != 1 for c in cells):
            return None
        return tuple((c["start_col_offset_idx"], bool(re.search(r"[^\W\d_]", c["text"])),
                      bool(re.search(r"\d", c["text"]))) for c in cells)
    repeated_start = next((r for r in range(total-1) if signature(r) is not None
                           and signature(r) == signature(r+1)), 0)
    boundary = min(total - 1, max(1, stop, repeated_start))
    return list(range(boundary)), "leading_layout_rows_and_parser_flags_unverified"


def _parts_with_prefix(source, prefix, tokenizer, budget):
    """Keep every source character while accounting for repeated context."""
    if budget is None:
        return [source]
    reserve = len(tokenizer.encode(prefix, add_special_tokens=True))
    allowance = budget - reserve - 8
    if allowance <= len(tokenizer.encode("", add_special_tokens=True)):
        raise ValueError("Repeated context leaves no source-text capacity")
    result = []
    for part in split_text(source, tokenizer, allowance):
        pending = [part]
        while pending:
            piece = pending.pop(0)
            if len(tokenizer.encode(prefix + piece, add_special_tokens=True)) <= budget:
                result.append(piece)
            elif len(piece) > 1:
                mid = len(piece) // 2
                pending[0:0] = [piece[:mid], piece[mid:]]
            else:
                raise ValueError("Context and one source character exceed budget")
    return result


def table_chunks(table, element, tokenizer, budget, strategy):
    rows = table_row_texts(table)
    context_rows, basis = leading_context_rows(table)
    context = "\n".join(rows[r] for r in context_rows)
    prefix = ("Leading table context (header roles unverified):\n" + context + "\n\n") if context_rows else ""
    inline = budget is None or len(tokenizer.encode(prefix, add_special_tokens=True)) + 16 < budget
    output = []
    def emit(piece, spans, role, repeated=""):
        record = _chunk_record(element, repeated + piece, strategy, budget, tokenizer)
        record.update({"table_ref": table["ref"], "table_chunk_role": role,
                       "table_source_spans": spans, "table_shape": table["shape"],
                       "table_context_rows": context_rows, "table_context_basis": basis,
                       "table_context_status": "candidate_unverified",
                       "table_context_inline": inline, "table_context_text": context,
                       "table_regions": table["regions"]})
        selected = {s["row"] for s in spans} | set(context_rows)
        record["table_cells"] = [dict(c) for c in table["raw_cells"]
                                 if any(c["start_row_offset_idx"] <= r < c["end_row_offset_idx"] for r in selected)]
        record["metadata"]["table_serialization"] = "source_rows_with_explicit_cell_spans"
        output.append(record)
    def row_span(row, start, end):
        return {"row": row, "start": start, "end": end, "text": rows[row][start:end],
                "source_sha256": _hash_text(rows[row])}
    # Context must exist as real budgeted chunks when it cannot fit beside data.
    if not inline:
        for row in context_rows:
            offset = 0
            for piece in split_text(rows[row], tokenizer, budget):
                emit(piece, [row_span(row, offset, offset+len(piece))], "context")
                offset += len(piece)
        prefix = ""
    body_rows = list(range(len(context_rows), len(rows)))
    if not body_rows:
        body_rows = list(range(len(rows)))
    pending_text, pending_spans = "", []
    def flush():
        nonlocal pending_text, pending_spans
        if pending_spans:
            emit(pending_text, pending_spans, "rows", prefix)
            pending_text, pending_spans = "", []
    for row in body_rows:
        text = rows[row]
        candidate = pending_text + ("\n" if pending_spans else "") + text
        if budget is None or len(tokenizer.encode(prefix+candidate, add_special_tokens=True)) <= budget:
            pending_text = candidate
            pending_spans.append(row_span(row, 0, len(text)))
            continue
        flush()
        if len(tokenizer.encode(prefix+text, add_special_tokens=True)) <= budget:
            pending_text = text
            pending_spans = [row_span(row, 0, len(text))]
        else:
            offset = 0
            for piece in _parts_with_prefix(text, prefix, tokenizer, budget):
                emit(piece, [row_span(row, offset, offset+len(piece))], "row_fragment", prefix)
                offset += len(piece)
    flush()
    # Inline context rows have separate verified spans, not just a trusted flag.
    if inline:
        for record in output:
            record["table_context_spans"] = [row_span(r, 0, len(rows[r])) for r in context_rows]
    return output


def table_coverage(tables, records):
    results = []
    for table in tables:
        rows = table_row_texts(table)
        relevant = [c for c in records if c.get("table_ref") == table["ref"]]
        ranges = collections.defaultdict(list)
        expected_context_rows, _ = leading_context_rows(table)
        expected_context = "\n".join(rows[r] for r in expected_context_rows)
        invalid = 0
        context_incomplete = []
        for chunk in relevant:
            if chunk.get("table_context_rows") != expected_context_rows or chunk.get("table_context_text") != expected_context:
                invalid += 1
            spans = chunk.get("table_source_spans", []) + chunk.get("table_context_spans", [])
            for span in spans:
                row, start, end = span["row"], span["start"], span["end"]
                valid = (0 <= row < len(rows) and 0 <= start <= end <= len(rows[row])
                         and span.get("source_sha256") == _hash_text(rows[row])
                         and span.get("text") == rows[row][start:end]
                         and span["text"] in chunk["text"])
                if valid:
                    ranges[row].append((start, end))
                else:
                    invalid += 1
            if chunk.get("table_chunk_role") != "context" and chunk.get("table_context_rows"):
                context = chunk["table_context_text"]
                if chunk.get("table_context_inline"):
                    complete = context in chunk["text"]
                else:
                    needed = set(chunk.get("required_context_chunk_ids", []))
                    actual = {c.get("id") for c in relevant if c.get("table_chunk_role") == "context"}
                    complete = bool(needed) and needed == actual
                if not complete:
                    context_incomplete.append(chunk.get("id"))
        missing = [r for r, text in enumerate(rows) if text and not _covered_intervals(len(text), ranges[r])]
        results.append({"ref": table["ref"], "missing_rows": missing, "invalid_spans": invalid,
                        "incomplete_context_chunks": context_incomplete,
                        "requires_linked_context": any(not c.get("table_context_inline", True) for c in relevant),
                        "header_semantics": "unverified",
                        "passed": bool(relevant) and not missing and not invalid and not context_incomplete})
    return {"tables_checked": len(results), "tables_failed": sum(not t["passed"] for t in results),
            "tables_requiring_linked_context": sum(t["requires_linked_context"] for t in results),
            "details": results}


def coalesce_verified_text(records, tokenizer, budget):
    """Pack adjacent verified text slices without crossing page or candidate-scope boundaries."""
    result = []
    pending = None
    def boundary(record):
        return (tuple(record.get("body_pages", [])),
                tuple(h["ref"] for h in record.get("heading_candidates", [])))
    for record in records:
        if not record.get("source_text_spans"):
            if pending is not None:
                result.append(pending)
                pending = None
            result.append(record)
            continue
        if pending is None:
            pending = record
            continue
        combined = pending["text"] + "\n" + record["text"]
        count = len(tokenizer.encode(combined, add_special_tokens=True))
        if boundary(pending) != boundary(record) or (budget is not None and count > budget):
            result.append(pending)
            pending = record
            continue
        pending["text"] = combined
        pending["contextualized_text"] = combined
        pending["tokens_with_special_tokens"] = count
        pending["source_text_spans"].extend(record["source_text_spans"])
        for key in ("element_refs", "element_ids", "context_refs"):
            pending[key] = list(dict.fromkeys(pending[key] + record[key]))
        pending["provenance"].extend(record.get("provenance", []))
        pending.setdefault("native_recovery_candidates", []).extend(record.get("native_recovery_candidates", []))
        pending["metadata"]["coalesced_verified_text"] = True
    if pending is not None:
        result.append(pending)
    return result


def assemble_table_context(record, records, tokenizer, max_tokens):
    """Resolve mandatory table context from actual chunk text; never silently truncate it."""
    if not record.get("required_context_chunk_ids"):
        text = record["contextualized_text"]
    else:
        by_id = {c["id"]:c for c in records}
        rows = collections.defaultdict(list)
        for chunk_id in record["required_context_chunk_ids"]:
            context = by_id.get(chunk_id)
            if not context or context.get("table_ref") != record.get("table_ref") or context.get("table_chunk_role") != "context":
                raise ValueError("Missing or unrelated required table context")
            for span in context["table_source_spans"]:
                if span["text"] not in context["text"]:
                    raise ValueError("Required context text does not match its source slice")
                rows[span["row"]].append(span)
        if sorted(rows) != record["table_context_rows"]:
            raise ValueError("Incomplete table context rows")
        resolved = []
        for row in sorted(rows):
            pieces = sorted(rows[row], key=lambda s:s["start"])
            text = ""
            for span in pieces:
                if span["start"] != len(text) or span["end"]-span["start"] != len(span["text"]):
                    raise ValueError("Required context has missing or overlapping source slices")
                text += span["text"]
            if any(s["source_sha256"] != _hash_text(text) for s in pieces):
                raise ValueError("Required context source hash mismatch")
            resolved.append(text)
        prefix = "\n".join(resolved)
        if prefix != record["table_context_text"]:
            raise ValueError("Resolved context differs from the recorded source rows")
        text = "Leading table context (header roles unverified):\n" + prefix + "\n\n" + record["text"]
    if len(tokenizer.encode(text, add_special_tokens=True)) > max_tokens:
        raise ValueError("Required table context exceeds the retrieval context budget")
    return text


def recover_page_deficits(doc, page, audit, options):
    """Retain native line witnesses when large parser regions hide repeated-word deficits.

    A word-count deficit does not identify which occurrence was omitted. Preserve all
    native lines containing that deficit, with coordinates and an explicit ambiguity
    marker, rather than inventing an assignment to a cell or a specific occurrence.
    """
    from docling_core.types.doc import ProvenanceItem, BoundingBox, CoordOrigin, DocItemLabel
    lines = page.extract_text_lines(layout=False)
    expected = counts(" ".join(line["text"] for line in lines))
    def document_counts():
        texts = []
        for item in doc.texts:
            if any(p.page_no == page.page_number for p in item.prov):
                text = item.text
                marker = getattr(item, "marker", "")
                if marker and not text.lstrip().startswith(marker):
                    text = marker + " " + text
                texts.append(text)
        for item in doc.tables:
            if any(p.page_no == page.page_number for p in item.prov):
                texts.extend(c.text for c in item.data.table_cells)
        return counts(" ".join(texts))
    missing = {token:n for token,n in (expected-document_counts()).items()
               if any(c.isalnum() for c in token)}
    witnesses = [line for line in lines if set(lexical(line["text"])).intersection(missing)]
    for line in witnesses:
        box = [line["x0"],line["top"],line["x1"],line["bottom"]]
        item = doc.add_text(label=DocItemLabel.TEXT,text=line["text"],
            prov=ProvenanceItem(page_no=page.page_number,
                bbox=BoundingBox(l=box[0],t=box[1],r=box[2],b=box[3],coord_origin=CoordOrigin.TOPLEFT),
                charspan=(0,len(line["text"]))))
        added = doc.body.children.pop()
        position = len(doc.body.children)
        for idx,ref in enumerate(doc.body.children):
            loc = region(ref.resolve(doc),doc)
            if loc and (loc[0],loc[1][1]) > (page.page_number,box[1]):
                position=idx
                break
        doc.body.children.insert(position,added)
        candidates=[t.self_ref for t in doc.tables if (loc:=region(t,doc))
                    and loc[0]==page.page_number
                    and intersection(box,loc[1])/max(1,area(box))>options["native_table_overlap"]]
        audit["native_supplements"].append({"ref":item.self_ref,"page":page.page_number,
            "bbox":box,"text":line["text"],"missing_local_tokens":{},
            "page_deficit_tokens":missing,"table_candidates":candidates,
            "cell_assignment":"unverified","source":"native_pdf_line",
            "reason":"page_lexical_deficit_witness",
            "occurrence_assignment":"ambiguous_all_matching_native_lines_retained",
            "may_duplicate_existing_evidence":True})
    remaining={token:n for token,n in (expected-document_counts()).items()
               if any(c.isalnum() for c in token)}
    audit.setdefault("native_page_coverage",[]).append({"page":page.page_number,
        "missing_alphanumeric_occurrences_before":sum(missing.values()),
        "missing_alphanumeric_occurrences_after":sum(remaining.values()),
        "native_witness_lines_added":len(witnesses),
        "method":"native line token-count coverage; not unique-occurrence or cell-assignment validation"})
