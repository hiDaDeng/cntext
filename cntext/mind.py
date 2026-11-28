import numpy as np
import scipy.spatial.distance
from scipy.stats import spearmanr
import itertools
from .model.utils import preprocess_line
from .io.utils import clean_text
from functools import lru_cache



def project_word(wv, a, b, cosine=False):
    """
    在向量空间中， 计算词语a在词语b上的投影值。

    Args:
        wv (KeyedVectors): 语言模型的KeyedVectors
        a : 词语a字符串或列表
        b:  词语字符串、词语列表、或某概念向量
        cosine (bool, optional): 投影值是否使用余弦相似度， 默认为False，返回a在b上的投影值； True时，返回a与b的余弦相似度。

    Returns:
        float: 词语a在词语b上的投影值。
    """

    # 计算向量 A 和向量 B
    if isinstance(a, str):
        vec_a = wv[a]
    else:
        vec_a = wv.get_mean_vector(a)

    if isinstance(b, np.ndarray):
        vec_b = b
    elif isinstance(b, str):
        vec_b = wv[b]
    else:
        vec_b = wv.get_mean_vector(b)
    if cosine:
        return np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    else:
        return np.dot(vec_a, vec_b) / np.linalg.norm(vec_b)
    
    
def project_text(wv, text, axis, lang='chinese', cosine=False):
    """
    Project a text onto a semantic axis.

    The text is tokenized with cntext's lightweight preprocessing for the
    selected language. Tokens that are not present in ``wv`` are ignored. The
    returned value is the mean projection of all in-vocabulary tokens onto the
    supplied axis. In WEPA applications, this value is interpreted as a
    text-based indicator of construct-related linguistic salience along a
    theory-defined semantic axis, not as a direct observation of a latent state.

    Args:
        wv (KeyedVectors): Embedding model or compatible object. It must
            support membership checks and vector lookup by token.
        text (str): Input text to score.
        axis (numpy.ndarray or list or tuple): A semantic-axis vector. If a list
            or tuple is provided, cntext uses ``wv.get_mean_vector(axis)``.
        lang (str): Text preprocessing language. Supported values are
            ``"chinese"`` and ``"english"``.
        cosine (bool): If ``False``, return scalar projection length. If
            ``True``, return cosine similarity to the axis.

    Returns:
        float: Mean projection score. Returns ``numpy.nan`` when the axis is
        invalid, the axis is a zero vector, or no in-vocabulary text tokens are
        available.
    """
    # 1. 检查概念轴向量的有效性
    if isinstance(axis, np.ndarray):
        vec_axis = axis
    elif isinstance(axis, list) or isinstance(axis, tuple):
        try:
            vec_axis = wv.get_mean_vector(axis)
        except KeyError:
            # If the list is empty or words don't exist, get_mean_vector might raise an error
            return np.nan
    else:
        # Invalid axis type
        return np.nan

    # 2. 检查概念轴向量是否为零向量
    if np.linalg.norm(vec_axis) == 0:
        return np.nan
    

    # 3. 处理文本并获取有效词汇
    words = preprocess_line(line=text,lang=lang)
    valid_words = [w for w in words if w in wv]
    
    if not valid_words:
        return np.nan

    # 4. 计算投影
    result = 0
    for w in valid_words:
        vec_w = wv[w]
        
        if cosine:
            res = np.dot(vec_w, vec_axis) / (np.linalg.norm(vec_w) * np.linalg.norm(vec_axis))
        else:
            res = np.dot(vec_w, vec_axis) / np.linalg.norm(vec_axis)
        result += res
        
    return result / len(valid_words)
        


def _validate_anchor_pole(words, argument_name, pole_name):
    if words is None:
        raise ValueError(f"{argument_name} must contain at least one {pole_name} anchor word.")
    try:
        if len(words) == 0:
            raise ValueError(f"{argument_name} must contain at least one {pole_name} anchor word.")
    except TypeError as exc:
        raise ValueError(f"{argument_name} must be a non-empty sequence of anchor words.") from exc


def generate_concept_axis(wv, poswords, negwords):
    """
    Construct a normalized semantic axis from positive and negative anchors.

    This function implements the core semantic-axis step used by the Word
    Embedding Projection Approach (WEPA). It averages vectors for the positive
    pole anchor words, averages vectors for the negative pole anchor words, and
    returns the normalized difference:

    ``mean(positive pole) - mean(negative pole)``.

    Args:
        wv (KeyedVectors): Embedding model or compatible object with
            ``get_mean_vector``.
        poswords (list): Non-empty list of positive pole anchor words.
        negwords (list): Non-empty list of negative pole anchor words.

    Returns:
        numpy.ndarray: Unit-length semantic-axis vector pointing from the
        negative pole toward the positive pole.

    Raises:
        ValueError: If either pole is missing or the resulting axis is a zero
        vector. A zero vector usually means that the two poles are identical,
        redundant, or unavailable in the embedding vocabulary.
    """
    _validate_anchor_pole(poswords, "poswords", "positive pole")
    _validate_anchor_pole(negwords, "negwords", "negative pole")

    # 计算两个概念的平均向量
    pos_vector = wv.get_mean_vector(poswords)
    neg_vector = wv.get_mean_vector(negwords)

    # 计算概念轴
    concept_axis = pos_vector - neg_vector

    # 检查是否为零向量
    norm = np.linalg.norm(concept_axis)
    if norm == 0:
        raise ValueError("Concept axis is a zero vector. Check input words for redundancy or similarity.")

    # 标准化向量
    concept_axis_normalized = concept_axis / norm
    
    return concept_axis_normalized


def _word_in_wv(wv, word):
    try:
        return word in wv
    except TypeError:
        try:
            wv.get_vector(word)
            return True
        except KeyError:
            return False


def _get_wv_vector(wv, word):
    if hasattr(wv, "get_vector"):
        return wv.get_vector(word)
    return wv[word]


def _normalize_rows(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return matrix / norms


def _alignment_vocab(reference_wv, target_wv, words=None):
    if words is None:
        reference_vocab = set(reference_wv.index_to_key)
        target_vocab = set(target_wv.index_to_key)
        common_vocab = reference_vocab & target_vocab
    else:
        common_vocab = {
            word for word in words
            if _word_in_wv(reference_wv, word) and _word_in_wv(target_wv, word)
        }
    return sorted(common_vocab)


def _orthogonal_alignment(reference_wv, target_wv, words=None):
    common_vocab = _alignment_vocab(reference_wv, target_wv, words=words)
    if len(common_vocab) < 2:
        raise ValueError("At least two shared words are required to align embedding spaces.")

    reference_matrix = np.array([_get_wv_vector(reference_wv, word) for word in common_vocab])
    target_matrix = np.array([_get_wv_vector(target_wv, word) for word in common_vocab])
    reference_matrix = _normalize_rows(reference_matrix)
    target_matrix = _normalize_rows(target_matrix)

    m = target_matrix.T.dot(reference_matrix)
    u, _, v = np.linalg.svd(m)
    return u.dot(v)


def _mean_vector_with_transform(wv, words, transform=None):
    vectors = []
    for word in words:
        if not _word_in_wv(wv, word):
            continue
        vector = _get_wv_vector(wv, word)
        if transform is not None:
            vector = vector.dot(transform)
        vectors.append(vector)

    if not vectors:
        vector_size = getattr(wv, "vector_size", None)
        if vector_size is None:
            try:
                vector_size = len(_get_wv_vector(wv, wv.index_to_key[0]))
            except (AttributeError, IndexError, KeyError):
                raise ValueError("Unable to infer vector size from the embedding model.")
        return np.zeros(vector_size)
    return np.mean(vectors, axis=0)


def _concept_axis_with_transform(wv, poswords, negwords, transform=None):
    _validate_anchor_pole(poswords, "poswords", "positive pole")
    _validate_anchor_pole(negwords, "negwords", "negative pole")

    pos_vector = _mean_vector_with_transform(wv, poswords, transform=transform)
    neg_vector = _mean_vector_with_transform(wv, negwords, transform=transform)
    axis = pos_vector - neg_vector
    norm = np.linalg.norm(axis)
    if norm == 0:
        raise ValueError("Concept axis is a zero vector. Check input words for redundancy or vocabulary coverage.")
    return axis / norm


def _axis_projection_score(wv, word, axis, transform=None):
    vector = _get_wv_vector(wv, word)
    if transform is not None:
        vector = vector.dot(transform)
    return np.dot(vector, axis) / np.linalg.norm(axis)


def _axis_cosine(axis1, axis2):
    denominator = np.linalg.norm(axis1) * np.linalg.norm(axis2)
    if denominator == 0:
        return np.nan
    return np.dot(axis1, axis2) / denominator


def _cosine_similarity(vec1, vec2):
    denominator = np.linalg.norm(vec1) * np.linalg.norm(vec2)
    if denominator == 0:
        return np.nan
    return np.dot(vec1, vec2) / denominator


def _mean_pairwise_cosine(vectors1, vectors2=None):
    similarities = []
    if vectors2 is None:
        pairs = itertools.combinations(vectors1, 2)
    else:
        pairs = itertools.product(vectors1, vectors2)

    for vec1, vec2 in pairs:
        similarity = _cosine_similarity(vec1, vec2)
        if not np.isnan(similarity):
            similarities.append(similarity)

    if not similarities:
        return np.nan
    return float(np.mean(similarities))


def _labeled_wvs(comparison_wvs):
    if hasattr(comparison_wvs, "items"):
        return list(comparison_wvs.items())
    return [(index, wv) for index, wv in enumerate(comparison_wvs)]


def anchor_pole_diagnostics(wv, poswords, negwords, return_frame=False):
    """
    Diagnose semantic separation between positive and negative anchor poles.

    The diagnostic follows the anchor-word validation logic used in the WEPA
    workflow: words within the same pole should be semantically closer to each
    other than words from opposite poles. It reports average cosine similarity
    within the positive pole, within the negative pole, and between the two
    poles.

    Args:
        wv (KeyedVectors): Embedding model or compatible object with word-vector
            lookup.
        poswords (list): Positive-pole anchor words.
        negwords (list): Negative-pole anchor words.
        return_frame (bool): If ``True``, return a one-row pandas DataFrame.
            Otherwise return a dictionary.

    Returns:
        dict or pandas.DataFrame: Diagnostic values including
        ``pos_within_cosine``, ``neg_within_cosine``, ``between_pole_cosine``,
        valid anchor counts, and ``separation_expected``. The latter is
        ``True`` when both within-pole similarities are greater than the
        between-pole similarity.

    Raises:
        ValueError: If either anchor pole is empty.
    """
    _validate_anchor_pole(poswords, "poswords", "positive pole")
    _validate_anchor_pole(negwords, "negwords", "negative pole")

    valid_poswords = [word for word in poswords if _word_in_wv(wv, word)]
    valid_negwords = [word for word in negwords if _word_in_wv(wv, word)]
    pos_vectors = [_get_wv_vector(wv, word) for word in valid_poswords]
    neg_vectors = [_get_wv_vector(wv, word) for word in valid_negwords]

    pos_within = _mean_pairwise_cosine(pos_vectors)
    neg_within = _mean_pairwise_cosine(neg_vectors)
    between = _mean_pairwise_cosine(pos_vectors, neg_vectors)
    separation_expected = bool(
        not np.isnan(pos_within)
        and not np.isnan(neg_within)
        and not np.isnan(between)
        and pos_within > between
        and neg_within > between
    )

    result = {
        "pos_within_cosine": pos_within,
        "neg_within_cosine": neg_within,
        "between_pole_cosine": between,
        "n_poswords": len(valid_poswords),
        "n_negwords": len(valid_negwords),
        "separation_expected": separation_expected,
    }

    if return_frame:
        import pandas as pd
        return pd.DataFrame([result])
    return result


def semantic_axis_stability(
    reference_wv,
    comparison_wvs,
    poswords,
    negwords,
    alignment_words=None,
    anchor_words=None,
    align=True,
    return_frame=False,
):
    """
    Diagnose semantic-axis stability across embedding models.

    This function implements the cross-temporal stability check described in
    the WEPA workflow. It compares each target embedding model with a reference
    model using two complementary indicators:

    1. axis cosine similarity: whether the construct axis keeps the same
       geometric orientation;
    2. anchor Spearman correlation: whether anchor words keep a similar
       rank-order position along the construct axis.

    When models were trained separately, set ``align=True`` so each target
    space is orthogonally aligned to the reference space before comparison.
    This diagnostic supports longitudinal comparability checks, but it is not
    a strict psychometric measurement-invariance test.

    Args:
        reference_wv (KeyedVectors): Full-period or otherwise preferred
            reference embedding model.
        comparison_wvs (dict or list): Target embedding models. A dict uses its
            keys as period labels; a list is labeled by integer position.
        poswords (list): Positive-pole anchor words.
        negwords (list): Negative-pole anchor words.
        alignment_words (list, optional): Shared words used for Procrustes
            alignment. If ``None``, all shared vocabulary is used.
        anchor_words (list, optional): Words used for rank-order consistency.
            Defaults to ``poswords + negwords``.
        align (bool): If ``True``, align each target model to the reference
            model before computing diagnostics.
        return_frame (bool): If ``True``, return a pandas DataFrame. Otherwise
            return a list of dictionaries.

    Returns:
        list or pandas.DataFrame: One row per target model with ``label``,
        ``axis_cosine``, ``anchor_spearman``, ``n_anchor_words``,
        ``n_alignment_words``, and ``aligned``.

    Raises:
        ValueError: If anchor poles are empty, a concept axis is invalid, or
        alignment is requested with fewer than two shared alignment words.
    """
    _validate_anchor_pole(poswords, "poswords", "positive pole")
    _validate_anchor_pole(negwords, "negwords", "negative pole")

    if anchor_words is None:
        anchor_words = list(poswords) + list(negwords)

    reference_axis = _concept_axis_with_transform(reference_wv, poswords, negwords)
    results = []

    for label, target_wv in _labeled_wvs(comparison_wvs):
        transform = None
        n_alignment_words = np.nan
        if align:
            shared_alignment_words = _alignment_vocab(
                reference_wv,
                target_wv,
                words=alignment_words,
            )
            n_alignment_words = len(shared_alignment_words)
            transform = _orthogonal_alignment(
                reference_wv,
                target_wv,
                words=shared_alignment_words,
            )

        target_axis = _concept_axis_with_transform(target_wv, poswords, negwords, transform=transform)
        common_anchor_words = [
            word for word in anchor_words
            if _word_in_wv(reference_wv, word) and _word_in_wv(target_wv, word)
        ]

        if len(common_anchor_words) >= 2:
            reference_scores = [
                _axis_projection_score(reference_wv, word, reference_axis)
                for word in common_anchor_words
            ]
            target_scores = [
                _axis_projection_score(target_wv, word, target_axis, transform=transform)
                for word in common_anchor_words
            ]
            rank_correlation = spearmanr(reference_scores, target_scores).correlation
        else:
            rank_correlation = np.nan

        results.append({
            "label": label,
            "axis_cosine": _axis_cosine(reference_axis, target_axis),
            "anchor_spearman": rank_correlation,
            "n_anchor_words": len(common_anchor_words),
            "n_alignment_words": n_alignment_words,
            "aligned": align,
        })

    if return_frame:
        import pandas as pd
        return pd.DataFrame(results)
    return results



def intersection_align_gensim(wv1, wv2, words=None):
    """
    计算两个gensim模型的交集，只保留两个模型的共有的词。

    Args:
        wv1 (KeyedVectors):  模型1的KeyedVectors
        wv2 (KeyedVectors): 模型2的KeyedVectors
        words (list, optional): 是否根据词典words对模型进行对齐， 对齐结束后的模型中含有的词不会超出words的范围； 默认None.

    Returns:
        List(KeyedVectors): 
    """

    # Get the vocab for each model
    vocab_wv1 = set(wv1.index_to_key)
    vocab_wv2 = set(wv2.index_to_key)
    #vocab_wv1 = set(wv1.wv.index_to_key)
    #vocab_wv2 = set(wv2.wv.index_to_key)

    # Find the common vocabulary
    common_vocab = vocab_wv1 & vocab_wv2
    if words: common_vocab &= set(words)

    # If no alignment necessary because vocab is identical...
    if not vocab_wv1 - common_vocab and not vocab_wv2 - common_vocab:
        return (wv1,wv2)

    # Otherwise sort by frequency (summed for both)
    common_vocab = list(common_vocab)
    common_vocab.sort(key=lambda w: wv1.get_vecattr(w, "count") + wv2.get_vecattr(w, "count"), reverse=True)
    # print(len(common_vocab))

    # Then for each model...
    for wvn in [wv1, wv2]:
        # Replace old syn0norm array with new one (with common vocab)
        indices = [wvn.key_to_index[w] for w in common_vocab]
        old_arr = wvn.vectors
        new_arr = np.array([old_arr[index] for index in indices])
        wvn.vectors = new_arr

        # Replace old vocab dictionary with new one (with common vocab)
        # and old index2word with new one
        new_key_to_index = {}
        new_index_to_key = []
        for new_index, key in enumerate(common_vocab):
            new_key_to_index[key] = new_index
            new_index_to_key.append(key)
        wvn.key_to_index = new_key_to_index
        wvn.index_to_key = new_index_to_key

    return (wv1,wv2)


def procrustes_align(base_wv, other_wv, words=None):
    """
    使用Procrustes算法对齐两个嵌入模型，以方便进行两个模型中语义比较的数据分析
    
    参考资料: 
       https://github.com/williamleif/histwords
       https://gist.github.com/quadrismegistus/09a93e219a6ffc4f216fb85235535faf
    
    Args:
        base_wv (gensim.models.keyedvectors.KeyedVectors): 基准语言模型
        other_wv (gensim.models.keyedvectors.KeyedVectors): 其他语言模型
        words (list, optional): 是否根据词典words对模型进行对齐， 对齐结束后的模型中含有的词不会超出words的范围； 默认None.
        
    Returns:
        _type_: _description_
    """

    # patch by Richard So [https://twitter.com/richardjeanso) (thanks!) to update this code for new version of gensim
    # base_wv.init_sims(replace=True)
    # other_wv.init_sims(replace=True)

    # make sure vocabulary and indices are aligned
    in_base_wv, in_other_wv = intersection_align_gensim(base_wv, other_wv, words=words)

    # re-filling the normed vectors
    in_base_wv.fill_norms(force=True)
    in_other_wv.fill_norms(force=True)

    # get the (normalized) embedding matrices
    base_vecs = in_base_wv.get_normed_vectors()
    other_vecs = in_other_wv.get_normed_vectors()

    # just a matrix dot product with numpy
    m = other_vecs.T.dot(base_vecs) 
    # SVD method from numpy
    u, _, v = np.linalg.svd(m)
    # another matrix operation
    ortho = u.dot(v) 
    # Replace original array with modified one, i.e. multiplying the embedding matrix by "ortho"
    other_wv.vectors = (in_other_wv.vectors).dot(ortho)    
    
    return other_wv



def semantic_centroid(wv, words):
    """
    计算多个词语的语义中心向量
    
    Args:
        wv (gensim.models.keyedvectors.KeyedVectors): 词向量模型
        words (list): 词语列表

    Returns:
        np.array: 语义中心向量
    """
    container = np.zeros(wv.vector_size)
    valid_words = 0  # 记录有效词的数量

    for word in words:
        try:
            container += wv.get_vector(word)
            valid_words += 1
        except KeyError:  # 忽略不在模型中的词
            continue
    if valid_words == 0:  # 如果没有有效词，返回零向量
        return container

    centroid = container / valid_words
    # 归一化语义中心向量
    norm_centroid = centroid / np.linalg.norm(centroid) if np.linalg.norm(centroid) != 0 else centroid
    return norm_centroid



    
def sematic_projection(wv, words, poswords, negwords, cosine=False, return_full=True):
    """
    计算词语在概念向量上的投影长度。 投影长度大于0表示语义上更接近poswords。
    
    注意概念向量轴是由poswords和negwords定义的。
   
    参考Grand, G., Blank, I.A., Pereira, F. and Fedorenko, E., 2022. Semantic projection recovers rich human knowledge of multiple object features from word embeddings. _Nature Human Behaviour_, pp.1-13.

    Args:
        wv (gensim.models.keyedvectors.KeyedVectors):  词向量模型
        words (list): 词语列表; animals = ['cat', 'dog', 'mouse']
        poswords (list): 词语列表;  poswords = ["large", "big", "huge"]
        negwords (list): 词语列表;  negwords = ["small", "little", "tiny"]
        cosine (bool): 是否使用余弦相似度，默认为False，返回投影值；True时返回余弦相似度
        return_full (bool): 是否返回完整元组列表，默认为True
        

    Returns:
        list: 词语在概念向量上的投影长度列表
    """

    proj_scores = []
    #确保词语在向量模型中
    concept_vector = wv.get_mean_vector(poswords) - wv.get_mean_vector(negwords)
    concept_vector_norm = np.linalg.norm(concept_vector)
    for word in words:
        try:
            any_vector = wv.get_vector(word)
        except KeyError:
            any_vector = np.zeros(wv.vector_size)
        if cosine:
            norm_any = np.linalg.norm(any_vector)
            norm_concept = concept_vector_norm
            denominator = norm_any * norm_concept
            if denominator == 0:
                proj_score = 0.0
            else:
                proj_score = np.dot(any_vector, concept_vector) / denominator
        else:
            proj_score = np.dot(any_vector, concept_vector) / concept_vector_norm
        
        proj_scores.append((word, round(proj_score, 2)))

    if return_full:
        return proj_scores
    else:
        return [score for _, score in proj_scores]

    
def sematic_distance(wv, words1, words2):
    """
    计算语义距离。 

    Args:
        wv (gensim.models.keyedvectors.KeyedVectors): 词向量模型
        words1 (list):   词语列表;  words1 = ['program','software', 'computer']
        words2 (list):   词语列表;  words2 = ["man", "he", "him"]
        
    Returns:
        float: 语义距离
    """
    words1_vector = wv.get_mean_vector(words1)
    words2_vector = wv.get_mean_vector(words2)
    dist = np.linalg.norm(words1_vector - words2_vector)
    return round(dist, 2)




def divergent_association_task(wv, words, minimum=7):
    """
    计算DAT分数

    参考资料:
        Olson, J. A., Nahas, J., Chmoulevitch, D., Cropper, S. J., & Webb, M. E. (2021). Naming unrelated words predicts creativity. Proceedings of the National Academy of Sciences, 118(25), e2022340118.

    Args:
        wv (gensim.models.keyedvectors.KeyedVectors): 词向量模型
        words (list): 词语列表;  words = ['program', 'software', 'computer']
        minimum (int, optional):  词语列表长度; Defaults to 7.

    Returns:
        float: DAT分数
    """
  
    # Keep only valid unique words
    uniques = []
    for word in words:
        try:
            wv.get_vector(word)
            uniques.append(word)
        except:
            pass
    

    # Keep subset of words
    if len(uniques) >= minimum:
        subset = uniques[:minimum]
    else:
        return None # Not enough valid words

    # Compute distances between each pair of words
    distances = []
    for word1, word2 in itertools.combinations(subset, 2):
        dist = scipy.spatial.distance.cosine(wv.get_vector(word1), wv.get_vector(word2))
        distances.append(dist)

    # Compute the DAT score (average semantic distance multiplied by 100)
    return (sum(distances) / len(distances)) * 100



def discursive_diversity_score(wv, words):
    """
    计算话语多样性得分
    
    参考资料:
        Lix, Katharina, Amir Goldberg, Sameer B. Srivastava, and Melissa A. Valentine. “Aligning differences: Discursive diversity and team performance.” Management Science 68, no. 11 (2022): 8430-8448.

    Args:
        wv (gensim.models.keyedvectors.KeyedVectors):   词向量模型
        words (list): 词语列表;  words = ['program','software', 'computer']

    Returns:
        float: 话语多样性得分
    """

    # 计算词嵌入向量的平均值
    embedding_vectors = []
    for word in words:
        try:
            embedding_vectors.append(wv.get_vector(word))
        except:
            pass
    centroid = np.mean(embedding_vectors, axis=0)
    
    # 计算词嵌入向量之间的余弦相似度
    pairwise_distances = [np.dot(centroid, embedding) / (np.linalg.norm(centroid) * np.linalg.norm(embedding)) for embedding in embedding_vectors]
    
    # 计算语言多样性得分
    diversity_score = np.mean(pairwise_distances)
    
    return diversity_score









###########################WEPA#########################################


# 使用类来管理缓存，避免修改numpy内置类型
class ConceptAxisCache:
    def __init__(self):
        self.cache = {}
        
    def get_cached_axis(self, wv, poswords, negwords):
        _validate_anchor_pole(poswords, "poswords", "positive pole")
        _validate_anchor_pole(negwords, "negwords", "negative pole")

        # 创建缓存键
        key = (id(wv), tuple(poswords), tuple(negwords))
        
        # 检查缓存中是否存在
        if key not in self.cache:
            # 计算并缓存概念轴
            self.cache[key] = generate_concept_axis(wv=wv, poswords=poswords, negwords=negwords)
            
        return self.cache[key]

# 创建全局缓存实例
_concept_axis_cache = ConceptAxisCache()



def wepa(wv, text, poswords, negwords, lang='chinese', cosine=False):
    """
    Score a text with the Word Embedding Projection Approach (WEPA).

    WEPA is a theory-driven semantic projection workflow. This convenience
    function constructs a semantic axis from positive and negative anchor words,
    caches that axis for repeated calls with the same embedding object and
    anchors, cleans the input text, and projects the text onto the axis.

    Scores indicate construct-related linguistic salience in text. They should
    not be interpreted as direct measurements of latent psychological states,
    clinical diagnoses, causal effects, or evidence of strict measurement
    invariance across platforms.

    Args:
        wv (KeyedVectors): Embedding model or compatible object. It must support
            vector lookup, membership checks, and ``get_mean_vector``.
        text (str): Single user-generated text or document to score.
        poswords (list): Non-empty positive pole anchor words for the construct.
        negwords (list): Non-empty negative pole anchor words for the construct.
        lang (str): Text preprocessing language. Supported values are
            ``"chinese"`` and ``"english"``.
        cosine (bool): If ``False``, use scalar projection length. If ``True``,
            use cosine similarity between token vectors and the semantic axis.

    Returns:
        float: WEPA score for the text. ``numpy.nan`` is returned when no
        in-vocabulary tokens can be scored.

    Raises:
        ValueError: If either anchor-word pole is empty or the semantic axis is
        a zero vector.
    """
    # 计算概念轴（使用缓存机制）
    axis_vec = _concept_axis_cache.get_cached_axis(wv, poswords, negwords)
    
    # 处理单个文本
    text = clean_text(text=text, lang=lang)
    proj_score = project_text(wv=wv, text=text, axis=axis_vec, lang=lang, cosine=cosine)
    return proj_score
