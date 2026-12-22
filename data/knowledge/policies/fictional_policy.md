# Northstar Analytics - Fictional Contract Review Policy

Document ID: ORG-001
Category: contract_policy

This synthetic internal policy exists only for software testing and demonstration. It is not legal advice, a statement of law, or a substitute for review by qualified counsel. Apply it only to the supplied contract text and the stated fictional facts.

## ORG-001-S01 Review method, evidence, and escalation

### Rules
- Classify what the text says separately from whether it matches this policy.
- Cite the exact contract words that support each finding and the exact policy section used to assess them. Do not invent text, terms, parties, dates, or governing law.
- If an expected contract section, schedule, definition, or incorporated document is missing, state that it was not supplied; do not assume its contents.
- Assess only the supplied clause unless the user supplies the full agreement. Conflicting provisions must be reported together without selecting a winner unless an explicit precedence clause resolves them.

### Severity
- **High:** uncapped or materially one-sided exposure, broad indemnity, uncontrolled sensitive-data use, loss of a material exit right, or another significant risk supported by direct text.
- **Medium:** a material preference is missed, a measurable control is incomplete, or a term is one-sided but bounded.
- **Low:** the supplied text materially matches the stated preference; this is not a statement that the contract is safe.
- **Uncertain:** text is missing, ambiguous, contradictory, outside the review scope, or insufficient to support a conclusion.

### Escalation and confidence
- Route all High and Uncertain findings to a human reviewer. Also escalate inconsistent documents, missing critical schedules, unclear risk allocation, and legal or jurisdiction-specific questions.
- Confidence is a qualitative evidence-coverage estimate, not a calibrated probability. Never use confidence to suppress a High-risk escalation. Escalate when the evidence is incomplete or confidence is below 0.75.
- A policy exception is acceptable only when the business owner and authorized reviewer, rationale, scope, and expiry are recorded outside the model output.

## ORG-001-S02 Liability limits and carve-outs

### Preferred rule
- Prefer a mutual aggregate cap tied to fees paid or payable during the preceding 12 months. State the cap amount or formula, measurement period, covered parties, claim aggregation, and whether the cap is shared or per party.
- Identify every carve-out and say explicitly whether it is inside or outside the cap. Review confidentiality breaches, data incidents, intellectual-property claims, fraud, and willful misconduct separately.
- Identify any consequential, indirect, special, or lost-profit exclusion and whether it applies mutually. Do not infer the meaning of undefined damage categories.

### Exceptions and severity
- A different cap or additional carve-out may be commercially approved, but the rationale, scope, and affected party must be explicit. There is no universal legally correct cap.
- High: one party is uncapped while the other is capped; a broad exclusion removes meaningful recourse; or major carve-outs are stated to be uncapped without an approved rationale.
- Medium: the cap period, calculation, covered claims, or carve-out treatment is missing or internally inconsistent.
- Low: mutual cap structure and carve-outs are explicit and match the approved commercial position.

### Evidence and escalation
- Quote the cap formula, period, mutuality, damage exclusion, and each relevant carve-out. Escalate conflicting cap formulas or undefined scope rather than choosing an interpretation.

## ORG-001-S03 Indemnification

### Preferred rule
- Prefer third-party claim indemnity limited to claims caused by the indemnifying party's breach, negligence, or infringement. Keep first-party direct-loss promises distinct from third-party indemnity.
- State covered claims, the responsible party, notice timing, defense control, cooperation, settlement consent, and who pays a judgment.
- A settlement must not impose an admission, payment, continuing obligation, or release on the protected party without its written consent.

### Exceptions and severity
- A party may accept a narrowly described additional claim type after documented business approval. Do not treat a broad phrase such as "all losses" as automatically limited to third-party claims.
- High: indemnity is unilateral for the other party's independent conduct, covers all losses without causal limits, or permits settlements binding the protected party without consent.
- Medium: procedure, notice, cooperation, or judgment allocation is incomplete or ambiguous.
- Low: reciprocal or appropriately scoped third-party protection and workable procedures are explicit.

### Evidence and escalation
- Quote the claim type, causal trigger, party allocation, and any procedure or settlement language. Escalate absent or conflicting defense-control terms.

## ORG-001-S04 Termination and renewal

### Preferred rule
- Prefer mutual termination for convenience on at least 30 days' written notice.
- Cause termination should identify a material breach and a defined cure period. If an immediate right is included, identify its narrow trigger and affected party.
- State initial term, renewal length, renewal notice deadline and method, and whether exit rights continue during renewal. Prefer at least 60 days' notice before automatic renewal.
- State the operational consequences of termination, including return or deletion of data, transition assistance if agreed, and payment for properly performed services.

### Exceptions and severity
- A different notice or cure period may be approved for a stated business reason; the preference is not a legal requirement.
- High: materially one-sided lock-in, immediate termination for any breach without a cure opportunity, or contradictory end dates with no precedence rule.
- Medium: convenience notice is shorter or one-sided, a cure period is missing, or renewal timing is materially shorter than the preference.
- Low: mutual rights, triggers, periods, and renewal mechanics are clear and approved.

### Evidence and escalation
- Quote the actual notice periods, trigger, cure language, and renewal mechanics. Escalate contradictory dates, unclear notice delivery, or missing incorporated renewal terms.

## ORG-001-S05 Confidentiality

### Preferred rule
- Limit use of confidential information to performing the agreement and require reasonable safeguards.
- Permit access only to personnel and approved service providers who need the information and are bound by written protections at least as protective as the agreement. The receiving party remains responsible for their compliance.
- State exceptions for information that is public without breach, already lawfully known, independently developed without use of protected information, or rightfully received without a duty of confidence. Require the party relying on an exception to support it with records where practicable.
- Set a clear survival period. Trade secrets and personal or sensitive data should remain protected while they retain that status or as otherwise approved.
- Require return or deletion at termination, subject to a narrow documented legal-retention or inaccessible backup exception.

### Exceptions and severity
- Disclosures required by law may be allowed with advance notice where legally permitted and reasonable cooperation. Do not infer that a general affiliate or contractor exception contains flow-down duties.
- High: unrestricted secondary use, disclosure without protection, or indefinite retention for unspecified purposes.
- Medium: short or undefined survival, broad recipient permissions, or an unclear exception.
- Low: permitted use, recipients, safeguards, exceptions, duration, and disposition are explicit.

### Evidence and escalation
- Quote use permissions, recipient scope, safeguards, exceptions, survival, and retention. Escalate broad marketing, analytics, model-training, or cross-customer use.

## ORG-001-S06 Data protection and privacy

### Preferred rule
- Limit customer data processing to documented service purposes and authorized instructions. Do not infer consent for advertising, unrelated analytics, model training, sale, or cross-customer use.
- Identify data types, processing purpose, access roles, security commitments, and approved subprocessors where supplied. Do not infer a security control from a general phrase such as "industry standard."
- Require prompt incident notice with a defined outer deadline. The synthetic Northstar preference is notice within 48 hours after confirmation of an incident affecting customer data; record a different approved deadline explicitly.
- At termination, return or delete customer data within 30 days, except narrowly retained copies required by documented law or inaccessible routine backups, which remain protected and are deleted on normal rotation.

### Exceptions and severity
- A specifically consented, purpose-limited secondary use may be approved in writing. Statutory or regulatory obligations must not be inferred; route them to counsel.
- High: unbounded data use, unauthorized model training, no meaningful safeguards for sensitive data, or no incident notice for customer-data impact.
- Medium: purpose, controls, access, notice deadline, subprocessor list, or deletion timing is materially incomplete.
- Low: purpose, safeguards, incident notice, and end-of-service handling are clear.

### Evidence and escalation
- Quote permitted processing purpose, prohibited use, security commitment, incident deadline, subprocessor language, and deletion rule. Escalate sensitive-data processing or an absent data-processing schedule.

## ORG-001-S07 Intellectual property

### Preferred rule
- Each party retains its pre-existing materials. Identify embedded tools, reusable methods, and third-party components; do not infer transfer or license from silence.
- State whether deliverables are assigned or licensed, the scope of permitted use, and any payment condition. The synthetic default is a perpetual internal-use license to paid deliverables, while provider tools remain with the provider.
- Identify third-party components and their applicable license terms. Do not promise rights that the contract does not grant.

### Exceptions and severity
- Assignment or broader use rights may be approved for specifically identified deliverables. Background materials require an express, sufficiently scoped license if needed to use a deliverable.
- High: a party's background IP is assigned unintentionally, or the customer receives no rights needed to use a paid deliverable.
- Medium: ownership, payment condition, embedded materials, or third-party rights are unclear.
- Low: background ownership, deliverable rights, and third-party components are allocated explicitly.

### Evidence and escalation
- Quote ownership, license scope, payment trigger, and component language. Escalate an absent schedule of embedded or third-party materials.

## ORG-001-S08 Payment and fees

### Preferred rule
- Prefer itemized invoices due net 30 from receipt, with a stated delivery method and a clear clock-start event.
- Permit good-faith disputes by written notice within a stated period. The customer may withhold only the genuinely disputed portion and must pay undisputed amounts on schedule.
- State any late charge as a defined rate or formula and trigger; do not allow unilateral discretionary penalties or compounding without express approval.
- Identify taxes, expenses, currency, price changes, and any set-off restrictions if relevant. Do not invent amounts absent from the text.

### Exceptions and severity
- Different payment periods may be approved with an owner and rationale. A billing dispute does not itself justify suspension of all services unless a separately approved, narrow process says so.
- High: no meaningful right to dispute invoice errors, payment of disputed amounts is required despite a good-faith dispute, or provider can suspend service immediately for a minor disputed amount.
- Medium: invoice timing, delivery, late-fee formula, or dispute deadline is missing or one-sided.
- Low: itemization, due date, dispute process, and undisputed-payment obligation are clear.

### Evidence and escalation
- Quote due date and clock start, dispute notice, withheld amount, late charge, and suspension trigger. Escalate conflicting invoice periods or undefined charges.

## ORG-001-S09 Service levels

### Preferred rule
- Define the service, availability target, measurement period, calculation, exclusions, reporting source, and maintenance notice. The synthetic preferred target for critical hosted services is at least 99.9% monthly availability; any alternative requires a documented service-owner decision.
- State service-credit calculation, claim method and deadline, and whether credits are exclusive. Define response and restoration targets separately.
- Include recovery-time or recovery-point objectives when the service owner identifies them as material; do not invent an objective from a generic uptime promise.

### Exceptions and severity
- A different target or credit may be approved for a stated service tier and risk tolerance.
- High: a critical service has no measurable commitment or remedy, or a sole-remedy clause removes recourse for material outages without review.
- Medium: target, exclusions, credits, response time, or claim window is incomplete or vague.
- Low: commitments are measurable and match the approved service tier.

### Evidence and escalation
- Quote the target, measurement window, exclusions, response/recovery metrics, credit, and exclusivity. Escalate when the referenced SLA or measurement method is absent.

## ORG-001-S10 Warranties and remedies

### Preferred rule
- State express service and deliverable warranties in measurable terms, such as material conformity to agreed documentation and performance with reasonable professional care.
- Define duration, notice of nonconformity, and a practical remedy such as correction, reperformance, or refund of the affected fee.
- Identify any disclaimer, exclusive remedy, and interaction with service levels. Do not infer implied warranties or legal enforceability.

### Exceptions and severity
- A narrow warranty may be limited by stated assumptions, customer dependencies, or third-party components, provided those limits are specific and do not erase the core commitment.
- High: an "as-is" or sole-remedy term eliminates all meaningful remedy for a material express promise.
- Medium: warranty scope, duration, remedy, or exclusions are missing or contradictory.
- Low: clear express commitments and proportionate remedies are stated.

### Evidence and escalation
- Quote each warranty, disclaimer, duration, and remedy. Escalate contradictory warranty and SLA remedies or missing incorporated specifications.

## ORG-001-S11 Governing terms and dispute resolution

### Preferred rule
- Record the governing law and dispute forum exactly as written. If either is absent, mark it missing; never supply a preferred jurisdiction as though it were in the contract.
- Prefer a staged business escalation with named roles or contacts and a defined negotiation period, while preserving access to urgent relief where expressly agreed.
- State whether arbitration, court proceedings, venue, language, and cost allocation apply, if present.

### Exceptions and severity
- Different venues or procedures require authorized review. No jurisdiction is presumed acceptable or legally enforceable by this synthetic policy.
- High: contradictory exclusive forums or a waiver that could materially restrict escalation without approval.
- Medium: governing law, venue, arbitration details, or escalation timeline is missing or ambiguous.
- Low: governing terms and escalation path are explicit and internally consistent.

### Evidence and escalation
- Quote the exact governing-law, venue, and escalation text. Escalate conflicts between the master agreement and an order or schedule.

## ORG-001-S12 Audit and records

### Preferred rule
- Define records to be retained, retention period, audit purpose, scope, notice, frequency, working hours, confidentiality, and cost allocation.
- Prefer at least 10 business days' notice and no more than one routine audit per year, except for a substantiated incident, material breach, or required regulator access.
- Use a proportionate, secure review that avoids unrelated customer information. The audited party should reasonably cooperate and remediate substantiated findings.

### Exceptions and severity
- A regulator or incident-driven audit may require broader or faster access; state the trigger and confidentiality safeguards. Do not infer a regulatory audit right from the parties' names.
- High: unrestricted access to systems or unrelated confidential data, or no safeguard for third-party data.
- Medium: audit scope, notice, frequency, records, or costs are undefined or one-sided.
- Low: purpose, scope, notice, frequency, records, and confidentiality are clear.

### Evidence and escalation
- Quote the audit trigger, scope, notice, frequency, records, and access method. Escalate a right to inspect live production systems or unrelated customer data.

## ORG-001-S13 Subcontracting

### Preferred rule
- Identify material subcontractors that may access customer data or perform critical services. Require advance notice and written flow-down obligations for confidentiality, security, privacy, and service commitments.
- The contracting provider remains responsible for its subcontractors' performance and acts under the agreement.
- Provide a reasonable objection or remediation path for a material subprocessor change where customer data or a critical service is affected.

### Exceptions and severity
- Routine providers with no access to customer data may be exempt if the contract states the boundary. Emergency replacement may be allowed with prompt notice and equivalent protections.
- High: unrestricted delegation of data processing or critical obligations without flow-down or provider responsibility.
- Medium: notice, objection, list, or responsibility language is incomplete.
- Low: scope, notice, flow-down, responsibility, and change handling are stated.

### Evidence and escalation
- Quote delegation rights, data access, notice, flow-down, responsibility, and objection language. Escalate an incorporated subprocessor list that was not supplied.

## ORG-001-S14 Force majeure

### Preferred rule
- Define qualifying events by reference to events beyond reasonable control and require prompt notice, reasonable mitigation, and updates.
- Excuse only affected obligations for the period and extent of the event. Payment for services already performed and confidentiality/data-protection safeguards continue.
- If a material interruption lasts more than 30 consecutive days, prefer a right for either party to terminate the affected service without penalty, with a stated transition and data-return process.

### Exceptions and severity
- A longer threshold may be approved for a critical dependency. Ordinary cost increases, preventable staffing shortages, or failures of a subcontractor that could have been mitigated are not automatically excused.
- High: a party may suspend all obligations indefinitely, retain customer data without a plan, or avoid payment for completed services.
- Medium: event scope, notice, mitigation, duration, or prolonged-outage exit is missing or vague.
- Low: trigger, mitigation, continued duties, and prolonged-event rights are explicit.

### Evidence and escalation
- Quote the event trigger, notice, mitigation, affected obligations, duration, payment treatment, and termination right. Escalate conflicts with data return or continuity obligations.
