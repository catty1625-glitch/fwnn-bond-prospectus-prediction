"""
Competitive advantage lexicon for bond prospectus analysis.
Adapted from IPO reference with bond-specific terms.
"""

# Advantage terms (positive indicators for bond performance)
ADVANTAGE_TERMS = [
    "strong credit rating", "investment grade", "stable cash flows",
    "diversified revenue streams", "low leverage ratio", "high interest coverage",
    "strong liquidity position", "robust debt service coverage", "consistent profitability",
    "market leadership", "competitive advantage", "strong market position",
    "experienced management", "proven track record", "regulatory compliance",
    "adequate collateral", "credit enhancement", "guarantee support",
    "strong financial metrics", "improving margins", "debt reduction",
    "operational efficiency", "cost optimization", "revenue growth",
    "market expansion", "strategic partnerships", "technological innovation",
    "asset quality", "low default risk", "creditworthy counterparties",
    "adequate reserves", "capital adequacy", "financial stability",
    "positive outlook", "upgrade potential", "strong covenants",
    "senior secured", "first lien", "priority claim", "collateralized",
    "government backing", "sovereign guarantee", "institutional support"
]

# Disadvantage terms (negative indicators for bond performance)
DISADVANTAGE_TERMS = [
    "high leverage", "elevated debt levels", "weak credit profile",
    "declining revenues", "operating losses", "negative cash flow",
    "default risk", "credit downgrade", "speculative grade",
    "regulatory concerns", "compliance issues", "legal disputes",
    "market volatility", "economic uncertainty", "industry headwinds",
    "concentration risk", "single customer dependency", "geographic concentration",
    "liquidity constraints", "refinancing risk", "maturity mismatch",
    "covenant violations", "restricted payments", "debt service pressure",
    "asset impairment", "write-downs", "provisioning",
    "management changes", "governance issues", "transparency concerns",
    "regulatory scrutiny", "investigation", "enforcement action",
    "subordinated", "unsecured", "junior lien", "limited recourse",
    "going concern", "restructuring", "workout", "distressed"
]

def expand_lexicon(seed_terms: list, method: str = "synonym") -> list:
    """
    Auto-expand lexicon from seed terms.
    
    Args:
        seed_terms: List of seed terms
        method: Expansion method ('synonym' or 'none')
        
    Returns:
        Expanded list of terms
    """
    if method == "none" or not seed_terms:
        return seed_terms
    
    # Simple expansion: add variations
    expanded = list(seed_terms)
    
    # Add common variations
    for term in seed_terms:
        term_lower = term.lower()
        # Add "strong" prefix variations
        if "strong" not in term_lower:
            expanded.append(f"strong {term}")
        # Add "high" prefix variations
        if "high" not in term_lower and "low" not in term_lower:
            expanded.append(f"high {term}")
    
    return list(set(expanded))  # Remove duplicates

