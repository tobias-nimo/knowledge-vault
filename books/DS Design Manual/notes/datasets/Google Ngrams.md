# Google Ngrams
Printed books have historically been one of the main repositories of human knowledge. Google digitized around 30 million books to improve search and provide access to out-of-print works. In the process, they created Google Ngrams, a tool that **tracks how frequently words and phrases appear in books over time**, generating over two billion time series that reveal changes in language and cultural trends. Try it at [books.google.com/ngrams](http://books.google.com/ngrams).

![[1-5.png]]
> The rise and fall of *data processing*. It was the dominant term in the punched-card and magnetic-tape era of the 1950s, and Computer Science did not eclipse it until 1980. *Data Science* is still almost invisible on this scale.

## Questions you could ask
Single time series are fun to view, but richer historical trends come from **aggregating many series**:
- How has the amount of **cursing** changed over time? Four-letter words seem to explode after 1960, but that may reflect lower publication standards rather than more cussing.
- How often do **new words** emerge and get popular, and do they stay or fade? Can we detect **meaning change**, such as *gay* shifting from happy to homosexual?
- Are **spelling standards** improving or deteriorating in the era of spell checkers? Rare words one character away from a common word are likely misspellings (*algorthm* vs. *algorithm*), and these can be aggregated across many words.
