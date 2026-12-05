"""On-chain smart-contract rules (MultiChain JavaScript Smart Filters).

Every node runs these before accepting a stream item, so the rules hold even
if the gateway or an admin tool is buggy or compromised. `PY_VALIDATORS`
mirrors them in Python for the in-memory test chain; tests check both agree.
"""
from __future__ import annotations

import json
import re

from .schema import CLINICAL_FIELDS, ROLES

AUDIT_EVENTS = ["MESSAGE_DELIVERED", "MESSAGE_DELIVERED_REDACTED", "MESSAGE_REJECTED", "AGENT_STATUS_CHANGED",
                "RECORD_ACCESSED", "RECORD_ACCESS_DENIED"]
AUDIT_KEYS = ["event", "msg_id", "referral_ref", "sender", "recipient", "task", "decision", "fields_delivered",
              "fields_removed", "violations", "policy_version", "payload_in_sha256", "payload_out_sha256",
              "gateway_sig", "ts", "reason_code", "agent", "status", "record_ref", "record_sha256"]
REFERRAL_STAGES = ["CREATED", "TRIAGED", "IN_SPECIALIST_REVIEW", "BOOKING_REQUESTED", "BOOKED", "ON_HOLD"]
REFERRAL_KEYS = ["referral_ref", "stage", "by", "ts", "authority_sig", "prev_stage"]

_COMMON_JS = """
function getData() {
  var item = getfilterstreamitem();
  var d = item.data;
  if (d && typeof d === 'object' && d.json !== undefined) { d = d.json; }
  return d;
}
function isObj(x) { return x !== null && typeof x === 'object' && !Array.isArray(x); }
function inList(v, list) { for (var i = 0; i < list.length; i++) { if (list[i] === v) return true; } return false; }
"""

AUDIT_JS = _COMMON_JS + """
var EVENTS = %(events)s; var KEYS = %(keys)s;
function filterstreamitem() {
  var d = getData();
  if (!isObj(d)) return "audit record must be a JSON object";
  if (!inList(d.event, EVENTS)) return "unknown audit event";
  for (var k in d) {
    if (!inList(k, KEYS)) return "field not allowed in audit log: " + k;
    var v = d[k];
    if (typeof v === 'string' && v.length > 140 && k !== 'gateway_sig') return "value too long (no message content on-chain): " + k;
  }
  var lists = ['fields_delivered', 'fields_removed', 'violations'];
  for (var i = 0; i < lists.length; i++) {
    var arr = d[lists[i]];
    if (arr === undefined) continue;
    if (!Array.isArray(arr)) return lists[i] + " must be a list";
    for (var j = 0; j < arr.length; j++) {
      if (typeof arr[j] !== 'string' || !/^[A-Za-z0-9_:.-]{2,60}$/.test(arr[j])) return "only field names / codes allowed in " + lists[i];
    }
  }
  return "";
}
""" % {"events": json.dumps(AUDIT_EVENTS), "keys": json.dumps(AUDIT_KEYS)}

POLICY_JS = _COMMON_JS + """
var ROLES = %(roles)s; var CLINICAL = %(clinical)s;
function filterstreamitem() {
  var d = getData();
  if (!isObj(d) || typeof d.version !== 'string' || !Array.isArray(d.edges)) return "policy needs version and edges";
  if (!/^[0-9a-f]{128}$/.test(d.authority_sig || '')) return "policy must carry the governance authority signature";
  for (var i = 0; i < d.edges.length; i++) {
    var e = d.edges[i];
    if (!inList(e.sender_role, ROLES) || !inList(e.recipient_role, ROLES)) return "unknown role in edge " + i;
    if (e.mode !== 'redact' && e.mode !== 'block') return "edge mode must be redact or block";
    if (!Array.isArray(e.allowed_fields)) return "allowed_fields must be a list";
    if (e.recipient_role === 'scheduling') {
      for (var j = 0; j < e.allowed_fields.length; j++) {
        if (inList(e.allowed_fields[j], CLINICAL)) return "INVARIANT: scheduling role may never receive clinical field " + e.allowed_fields[j];
      }
    }
  }
  return "";
}
""" % {"roles": json.dumps(list(ROLES)), "clinical": json.dumps(CLINICAL_FIELDS)}

REGISTRY_JS = _COMMON_JS + """
var ROLES = %(roles)s;
function filterstreamitem() {
  var d = getData();
  if (!isObj(d)) return "registry record must be an object";
  if (!/^did:medgov:[a-z0-9_-]+:[a-z0-9_-]+$/.test(d.did || '')) return "invalid DID";
  if (!inList(d.role, ROLES)) return "invalid role";
  if (!inList(d.status, ['active', 'suspended', 'revoked'])) return "invalid status";
  if (!/^[0-9a-f]{64}$/.test(d.sign_pub || '') || !/^[0-9a-f]{64}$/.test(d.enc_pub || '')) return "public keys must be 32-byte hex";
  if (!/^[0-9a-f]{128}$/.test(d.authority_sig || '')) return "missing governance authority signature";
  return "";
}
""" % {"roles": json.dumps(list(ROLES))}

REFERRAL_JS = _COMMON_JS + """
var STAGES = %(stages)s; var KEYS = %(keys)s;
function filterstreamitem() {
  var d = getData();
  if (!isObj(d)) return "referral record must be an object";
  for (var k in d) { if (!inList(k, KEYS)) return "field not allowed in referral state: " + k; }
  if (!/^[0-9a-f]{32}$/.test(d.referral_ref || '')) return "referral_ref must be a 32-hex pseudonym (no raw IDs)";
  if (!inList(d.stage, STAGES)) return "invalid stage";
  return "";
}
""" % {"stages": json.dumps(REFERRAL_STAGES), "keys": json.dumps(REFERRAL_KEYS)}

JS_FILTERS = {"audit_log": ("audit_guard", AUDIT_JS), "access_policy": ("policy_invariant", POLICY_JS),
              "agent_registry": ("registry_guard", REGISTRY_JS), "referral_state": ("referral_guard", REFERRAL_JS)}


# ---- Python mirrors (used by MemoryChain and as a pre-check) --------------
_NAME = re.compile(r"^[A-Za-z0-9_:.-]{2,60}$")


def _audit(d):
    if not isinstance(d, dict): return "audit record must be a JSON object"
    if d.get("event") not in AUDIT_EVENTS: return "unknown audit event"
    for k, v in d.items():
        if k not in AUDIT_KEYS: return f"field not allowed in audit log: {k}"
        if isinstance(v, str) and len(v) > 140 and k != "gateway_sig": return f"value too long (no message content on-chain): {k}"
    for k in ("fields_delivered", "fields_removed", "violations"):
        if k in d:
            if not isinstance(d[k], list): return f"{k} must be a list"
            if any(not isinstance(x, str) or not _NAME.match(x) for x in d[k]): return f"only field names / codes allowed in {k}"
    return ""


def _policy(d):
    if not isinstance(d, dict) or not isinstance(d.get("version"), str) or not isinstance(d.get("edges"), list):
        return "policy needs version and edges"
    if not re.fullmatch(r"[0-9a-f]{128}", d.get("authority_sig", "")): return "policy must carry the governance authority signature"
    for i, e in enumerate(d["edges"]):
        if e.get("sender_role") not in ROLES or e.get("recipient_role") not in ROLES: return f"unknown role in edge {i}"
        if e.get("mode") not in ("redact", "block"): return "edge mode must be redact or block"
        if not isinstance(e.get("allowed_fields"), list): return "allowed_fields must be a list"
        if e["recipient_role"] == "scheduling":
            for f in e["allowed_fields"]:
                if f in CLINICAL_FIELDS: return f"INVARIANT: scheduling role may never receive clinical field {f}"
    return ""


def _registry(d):
    if not isinstance(d, dict): return "registry record must be an object"
    if not re.fullmatch(r"did:medgov:[a-z0-9_-]+:[a-z0-9_-]+", d.get("did", "")): return "invalid DID"
    if d.get("role") not in ROLES: return "invalid role"
    if d.get("status") not in ("active", "suspended", "revoked"): return "invalid status"
    if not re.fullmatch(r"[0-9a-f]{64}", d.get("sign_pub", "")) or not re.fullmatch(r"[0-9a-f]{64}", d.get("enc_pub", "")):
        return "public keys must be 32-byte hex"
    if not re.fullmatch(r"[0-9a-f]{128}", d.get("authority_sig", "")): return "missing governance authority signature"
    return ""


def _referral(d):
    if not isinstance(d, dict): return "referral record must be an object"
    for k in d:
        if k not in REFERRAL_KEYS: return f"field not allowed in referral state: {k}"
    if not re.fullmatch(r"[0-9a-f]{32}", d.get("referral_ref", "")): return "referral_ref must be a 32-hex pseudonym (no raw IDs)"
    if d.get("stage") not in REFERRAL_STAGES: return "invalid stage"
    return ""


PY_VALIDATORS = {"audit_log": _audit, "access_policy": _policy, "agent_registry": _registry, "referral_state": _referral}
