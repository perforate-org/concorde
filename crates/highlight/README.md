# concorde-highlight

Snippets and highlights for full-text search. The caller analyzes the text the way its index
does and says where the query matched ([`Mark`]s: byte spans, the query part each matched and
that part's weight); this crate picks the window of the text that holds the most weight and
returns it with the matches marked, or every match over the whole text. Offsets are counted in
characters (Unicode scalar values), so a client in any language can cut the text with them.

It knows nothing of analyzers or indexes: Gleaph and Oleaph share it.
