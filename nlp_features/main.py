"""
main.py
main entrypoint
"""
from datetime import datetime
import textdescriptives
from . import pos_tagging as pos_t
from . import semantic_complexity as sem_c
from . import syntactic_complexity as syn_c
from . import lexical_variation as lex_v
from . import syntactic_errors as syn_e
from . import lexical_repetition as lex_r
from . import similarity as sim

from .nlp_utility import NLPUtil

def get_sample_files():
    """
    get list of sample files
    """
    sentence = 'sample_text/sentence.txt'
    paragraph = 'sample_text/paragraph.txt'
    story = 'sample_text/story.txt'
    repeated = 'sample_text/repeated-words-paragraph.txt'
    return [sentence, paragraph, story, repeated]

def main():
    """
    run all the functions
    """
    model = 'en_core_web_lg'
    sample_files = get_sample_files()
    iso_now = datetime.now().isoformat().replace(':', '-').replace('.', '-')
    for filepath in sample_files:
        pipe_list = ['textdescriptives/dependency_distance']
        nlp_util = NLPUtil(model, filepath, pipe_list=pipe_list, do_write_json=False)
        tag_list = ['POS', 'TAG']
        pos_t.pos_tag_ratio(nlp_util, tag_list, amount=100)

        pos_to_list = {'nouns': ['NOUN', 'PROPN'], 'pronouns': ['PRON'],
            'conjunctions': ['CONJ', 'CCONJ', 'SCONJ']}
        pos_t.alpha_pos_ratio(nlp_util, pos_to_list=pos_to_list)

        pos_to_list = {'nouns': ['NOUN', 'PROPN'], 'pronouns': ['PRON'],
            'conjunctions': ['CONJ', 'CCONJ', 'SCONJ']}
        pos_t.alpha_pos_ratio_sentences(nlp_util, pos_to_list=pos_to_list)

        sem_c.idea_density_sentences(nlp_util)

        sem_c.abstractness(nlp_util)
        sem_c.age_of_acquisition(nlp_util)
        sem_c.semantic_ambiguity(nlp_util)
        sem_c.word_familiarity(nlp_util)
        sem_c.word_frequency(nlp_util)
        sem_c.word_prevalence(nlp_util)

        syn_c.tense_inflected_verbs(nlp_util)
        syn_c.dependency_distance(nlp_util)
        lex_v.moving_type_token_ratio(nlp_util)

        syn_e.nonword_frequency(nlp_util, amount=100)

        lex_r.word_repetition(nlp_util)
        sim.doc_similarity(nlp_util)
        if 'sentence.txt' not in filepath:
            sim.sent_similarity(nlp_util)
        if nlp_util.data != {}:
            nlp_util.write_all_data(iso_now)

if __name__ == '__main__':
    main()
