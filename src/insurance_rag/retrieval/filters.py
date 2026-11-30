
FILTERS={"document_id","document_version","source_sha256","pages","table_ref"}

def validate_filters(filters):
    if set(filters)-FILTERS:raise ValueError("Unsupported or unverified metadata filter")
    for key,value in filters.items():
        if key=="pages":
            if not isinstance(value,list) or not value or any(type(x)!=int or x<1 for x in value):
                raise ValueError("pages must be positive page numbers")
        elif not isinstance(value,str) or not value:
            raise ValueError("Filter must be a nonempty string")

def matches(record,filters):
    return all(bool(set(value)&set(record.get("body_pages",[]))) if key=="pages"
               else record.get(key)==value for key,value in filters.items())
