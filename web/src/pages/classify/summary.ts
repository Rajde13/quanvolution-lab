const COUNT = ['None', 'One', 'Two', 'Three', 'Four', 'All five']

/** The five guesses in a sentence or two; `answer` is known for samples only. */
export function summary(guesses: string[], answer?: string): string {
  if (answer !== undefined) {
    const right = guesses.filter((g) => g === answer).length
    const who = right === 5 ? COUNT[5] : `${COUNT[right]} of the five`
    return `The right answer is ${answer}. ${who} ${right < 2 ? 'gets' : 'get'} it.`
  }
  const votes = [...new Set(guesses)].map((g) => ({ g, n: guesses.filter((x) => x === g).length })).sort((a, b) => b.n - a.n)
  if (votes.length === 1) return `All five say ${guesses[0]}.`
  return `They disagree: ${votes.map(({ g, n }) => `${COUNT[n].toLowerCase()} ${n === 1 ? 'says' : 'say'} ${g}`).join(', ')}.`
}
