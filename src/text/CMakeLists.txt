add_library(qwedit_text STATIC
  bpe_tokenizer.cpp
)
target_link_libraries(qwedit_text PUBLIC
  qwedit_headers
  qwedit_third_party
  ${UTF8PROC_LIB}
)
