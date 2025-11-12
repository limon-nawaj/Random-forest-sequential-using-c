/*
 * Sequential Random Forest Implementation in C
 *
 * This code implements a Random Forest classifier from scratch using C.
 * It includes data loading, decision tree construction, bootstrap sampling,
 * and prediction functionalities.
 *
 * FEATURES:
 * - Handles any label type (string or numeric)
 * - Auto-detects and encodes categorical features
 * - Detects and skips header rows
 * - Auto-detects label column position
 * - Works with binary and multi-class classification
 *
 * Compilation: gcc -o random_forest_seq random_forest_sequential.c -lm
 * Usage: ./random_forest_seq <csv_file> [n_trees] [max_depth]
 *
 * CSV Format: Any tabular data with headers
 * Example: ./random_forest_seq churn_1M.csv 50 10
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <ctype.h>

// Label encoder for string labels
typedef struct {
    char** class_names;   // Array of unique class names
    int n_classes;        // Number of unique classes
    int* class_counts;    // Count of samples per class
} LabelEncoder;

// Categorical feature encoder
typedef struct {
    char*** category_names;  // Array of category names for each feature
    int* n_categories;       // Number of categories per feature
    int* is_categorical;     // 1 if feature is categorical, 0 if numeric
    int n_features;          // Number of features
} FeatureEncoder;

// Column information
typedef struct {
    char** column_names;  // Column names from header
    int n_columns;        // Total number of columns
    int label_col_idx;    // Index of label column
} ColumnInfo;

typedef struct {
    double** data;        // Feature matrix (n_samples x n_features)
    int* labels;          // Class labels (encoded as integers)
    int n_samples;        // Number of samples
    int n_features;       // Number of features
    int n_classes;        // Number of classes
} Dataset;

typedef struct TreeNode {
    // For internal nodes
    int feature_index;           // Feature used for split (-1 for leaf)
    double threshold;            // Split threshold
    struct TreeNode* left;       // Left child
    struct TreeNode* right;      // Right child
    
    // For leaf nodes
    int is_leaf;                 // 1 if leaf, 0 if internal
    int prediction;              // Predicted class (for leaf)
    int n_samples;               // Number of samples at this node
} TreeNode;

typedef struct {
    TreeNode** trees;            // Array of tree pointers
    int n_trees;                 // Number of trees in forest
    int max_depth;               // Maximum tree depth
    int min_samples_split;       // Minimum samples to split
    int max_features;            // Number of features to consider per split
} RandomForest;

// *****************UTILITY FUNCTIONS*******************

// Trim whitespace from string
void trim_whitespace(char* str) {
    char* start = str;
    char* end;

    // Trim leading space
    while(isspace((unsigned char)*start)) start++;

    // All spaces?
    if(*start == 0) {
        *str = 0;
        return;
    }

    // Trim trailing space
    end = start + strlen(start) - 1;
    while(end > start && (isspace((unsigned char)*end) || *end == '\n' || *end == '\r')) end--;

    // Write new null terminator
    end[1] = '\0';

    // Move trimmed string to beginning
    if (start != str) {
        memmove(str, start, strlen(start) + 1);
    }
}

// Check if string is numeric
int is_numeric_string(const char* str) {
    if (str == NULL || *str == '\0') return 0;

    char* endptr;
    strtod(str, &endptr);

    // If the entire string was consumed, it's a number
    return (*endptr == '\0' || *endptr == '\n' || *endptr == '\r');
}

// Safe string copy
char* safe_strdup(const char* str) {
    if (str == NULL) return NULL;
    size_t len = strlen(str);
    char* copy = (char*)malloc(len + 1);
    if (copy) {
        strcpy(copy, str);
    }
    return copy;
}

// Allocate dataset
Dataset* allocate_dataset(int n_samples, int n_features, int n_classes) {
    Dataset* dataset = (Dataset*)malloc(sizeof(Dataset));
    dataset->n_samples = n_samples;
    dataset->n_features = n_features;
    dataset->n_classes = n_classes;
    
    dataset->data = (double**)malloc(n_samples * sizeof(double*));
    for (int i = 0; i < n_samples; i++) {
        dataset->data[i] = (double*)malloc(n_features * sizeof(double));
    }
    
    dataset->labels = (int*)malloc(n_samples * sizeof(int));
    
    return dataset;
}

// Free dataset
void free_dataset(Dataset* dataset) {
    for (int i = 0; i < dataset->n_samples; i++) {
        free(dataset->data[i]);
    }
    free(dataset->data);
    free(dataset->labels);
    free(dataset);
}

// ***********************LABEL AND FEATURE ENCODING***********************

// Create label encoder
LabelEncoder* create_label_encoder() {
    LabelEncoder* encoder = (LabelEncoder*)malloc(sizeof(LabelEncoder));
    encoder->class_names = NULL;
    encoder->n_classes = 0;
    encoder->class_counts = NULL;
    return encoder;
}

// Find or add class to encoder
int encode_label(LabelEncoder* encoder, const char* label_str) {
    // Search for existing class
    for (int i = 0; i < encoder->n_classes; i++) {
        if (strcmp(encoder->class_names[i], label_str) == 0) {
            encoder->class_counts[i]++;
            return i;
        }
    }

    // Add new class
    encoder->n_classes++;
    encoder->class_names = (char**)realloc(encoder->class_names,
                                          encoder->n_classes * sizeof(char*));
    encoder->class_counts = (int*)realloc(encoder->class_counts,
                                          encoder->n_classes * sizeof(int));

    encoder->class_names[encoder->n_classes - 1] = safe_strdup(label_str);
    encoder->class_counts[encoder->n_classes - 1] = 1;

    return encoder->n_classes - 1;
}

// Free label encoder
void free_label_encoder(LabelEncoder* encoder) {
    if (encoder == NULL) return;

    for (int i = 0; i < encoder->n_classes; i++) {
        free(encoder->class_names[i]);
    }
    free(encoder->class_names);
    free(encoder->class_counts);
    free(encoder);
}

// Print label encoder info
void print_label_encoder_info(LabelEncoder* encoder, int total_samples) {
    printf("\n=== Label Information ===\n");
    printf("Number of classes: %d\n", encoder->n_classes);
    printf("Class mapping:\n");
    for (int i = 0; i < encoder->n_classes; i++) {
        float percentage = (float)encoder->class_counts[i] / total_samples * 100.0f;
        printf("  %s -> %d (%d samples, %.1f%%)\n",
               encoder->class_names[i], i, encoder->class_counts[i], percentage);
    }
}

// Create feature encoder
FeatureEncoder* create_feature_encoder(int n_features) {
    FeatureEncoder* encoder = (FeatureEncoder*)malloc(sizeof(FeatureEncoder));
    encoder->n_features = n_features;
    encoder->category_names = (char***)calloc(n_features, sizeof(char**));
    encoder->n_categories = (int*)calloc(n_features, sizeof(int));
    encoder->is_categorical = (int*)calloc(n_features, sizeof(int));
    return encoder;
}

// Encode categorical feature value
double encode_categorical_feature(FeatureEncoder* encoder, int feature_idx, const char* value_str) {
    if (!encoder->is_categorical[feature_idx]) {
        // Not categorical - return as numeric
        return atof(value_str);
    }

    // Search for existing category
    for (int i = 0; i < encoder->n_categories[feature_idx]; i++) {
        if (strcmp(encoder->category_names[feature_idx][i], value_str) == 0) {
            return (double)i;
        }
    }

    // Add new category
    int cat_idx = encoder->n_categories[feature_idx];
    encoder->n_categories[feature_idx]++;

    encoder->category_names[feature_idx] = (char**)realloc(
        encoder->category_names[feature_idx],
        encoder->n_categories[feature_idx] * sizeof(char*));

    encoder->category_names[feature_idx][cat_idx] = safe_strdup(value_str);

    return (double)cat_idx;
}

// Free feature encoder
void free_feature_encoder(FeatureEncoder* encoder) {
    if (encoder == NULL) return;

    for (int i = 0; i < encoder->n_features; i++) {
        if (encoder->category_names[i]) {
            for (int j = 0; j < encoder->n_categories[i]; j++) {
                free(encoder->category_names[i][j]);
            }
            free(encoder->category_names[i]);
        }
    }

    free(encoder->category_names);
    free(encoder->n_categories);
    free(encoder->is_categorical);
    free(encoder);
}

// *********************CSV LOADING WITH AUTO-DETECTION*****************

// Detect if first row is header
int detect_header(const char* filename) {
    FILE* file = fopen(filename, "r");
    if (!file) return 0;

    char line[10000];
    if (!fgets(line, sizeof(line), file)) {
        fclose(file);
        return 0;
    }
    fclose(file);

    // Parse first row
    char* token = strtok(line, ",");
    int numeric_count = 0;
    int total_count = 0;

    while (token != NULL) {
        total_count++;
        trim_whitespace(token);
        if (is_numeric_string(token)) {
            numeric_count++;
        }
        token = strtok(NULL, ",");
    }

    // If less than 50% numeric, likely a header
    return (numeric_count < total_count / 2);
}

// Parse header and detect label column
ColumnInfo* parse_header(const char* filename) {
    FILE* file = fopen(filename, "r");
    if (!file) return NULL;

    char line[10000];
    if (!fgets(line, sizeof(line), file)) {
        fclose(file);
        return NULL;
    }
    fclose(file);

    ColumnInfo* col_info = (ColumnInfo*)malloc(sizeof(ColumnInfo));
    col_info->n_columns = 0;
    col_info->column_names = NULL;
    col_info->label_col_idx = -1;

    // Count columns
    char line_copy[10000];
    strcpy(line_copy, line);
    char* token = strtok(line_copy, ",");
    while (token != NULL) {
        col_info->n_columns++;
        token = strtok(NULL, ",");
    }

    // Allocate column names
    col_info->column_names = (char**)malloc(col_info->n_columns * sizeof(char*));

    // Parse column names
    strcpy(line_copy, line);
    token = strtok(line_copy, ",");
    int col_idx = 0;

    // Known label column names
    const char* label_names[] = {"label", "class", "target", "diagnosis",
                                 "category", "y", "output", "result",
                                 "churn", "species", "survived", "fraud"};
    int n_label_names = 12;

    while (token != NULL && col_idx < col_info->n_columns) {
        trim_whitespace(token);
        col_info->column_names[col_idx] = safe_strdup(token);

        // Check if this is a label column
        for (int i = 0; i < n_label_names; i++) {
            char lower_token[256];
            strcpy(lower_token, token);
            for (int j = 0; lower_token[j]; j++) {
                lower_token[j] = tolower(lower_token[j]);
            }

            if (strcmp(lower_token, label_names[i]) == 0) {
                col_info->label_col_idx = col_idx;
                break;
            }
        }

        col_idx++;
        token = strtok(NULL, ",");
    }

    // If no label column found, use last column
    if (col_info->label_col_idx == -1) {
        col_info->label_col_idx = col_info->n_columns - 1;
    }

    return col_info;
}

// Count data rows (excluding header if present)
int count_data_rows(const char* filename, int has_header) {
    FILE* file = fopen(filename, "r");
    if (!file) return 0;

    char line[10000];
    int count = 0;

    if (has_header && fgets(line, sizeof(line), file)) {
        // Skip header
    }

    while (fgets(line, sizeof(line), file)) {
        count++;
    }

    fclose(file);
    return count;
}

// CSV loader with encoding
Dataset* load_csv(const char* filename, LabelEncoder** label_enc_out,
                           FeatureEncoder** feat_enc_out, ColumnInfo** col_info_out) {
    printf("\n=== Loading CSV File ===\n");
    printf("File: %s\n", filename);

    // Detect header
    int has_header = detect_header(filename);
    printf("Header detected: %s\n", has_header ? "Yes" : "No");

    // Parse header and column info
    ColumnInfo* col_info = NULL;
    if (has_header) {
        col_info = parse_header(filename);
        printf("Columns: %d\n", col_info->n_columns);
        printf("Label column: %s (index %d)\n",
               col_info->column_names[col_info->label_col_idx],
               col_info->label_col_idx);
    } else {
        // No header - assume last column is label
        FILE* f = fopen(filename, "r");
        char line[10000];
        fgets(line, sizeof(line), f);
        fclose(f);

        int n_cols = 1;
        for (int i = 0; line[i]; i++) {
            if (line[i] == ',') n_cols++;
        }

        col_info = (ColumnInfo*)malloc(sizeof(ColumnInfo));
        col_info->n_columns = n_cols;
        col_info->label_col_idx = n_cols - 1;
        col_info->column_names = NULL;
    }

    // Count data rows
    int n_samples = count_data_rows(filename, has_header);
    int n_features = col_info->n_columns - 1;  // Exclude label column
    printf("Samples: %d\n", n_samples);
    printf("Features: %d\n", n_features);

    // Create encoders
    LabelEncoder* label_enc = create_label_encoder();
    FeatureEncoder* feat_enc = create_feature_encoder(n_features);

    // First pass: detect categorical features and build encoders
    FILE* file = fopen(filename, "r");
    char line[10000];

    if (has_header) {
        fgets(line, sizeof(line), file);  // Skip header
    }

    // Sample first 100 rows to detect feature types
    int sample_count = 0;
    int* numeric_counts = (int*)calloc(n_features, sizeof(int));

    while (fgets(line, sizeof(line), file) && sample_count < 100) {
        char line_copy[10000];
        strcpy(line_copy, line);

        char* token = strtok(line_copy, ",");
        int col_idx = 0;
        int feat_idx = 0;

        while (token != NULL && col_idx < col_info->n_columns) {
            trim_whitespace(token);

            if (col_idx != col_info->label_col_idx) {
                // This is a feature
                if (is_numeric_string(token)) {
                    numeric_counts[feat_idx]++;
                }
                feat_idx++;
            }

            col_idx++;
            token = strtok(NULL, ",");
        }

        sample_count++;
    }

    // Mark categorical features (< 80% numeric)
    int n_categorical = 0;
    for (int i = 0; i < n_features; i++) {
        if (sample_count > 0 && numeric_counts[i] < sample_count * 0.8) {
            feat_enc->is_categorical[i] = 1;
            n_categorical++;
        }
    }

    free(numeric_counts);
    printf("Categorical features: %d\n", n_categorical);

    // Second pass: load data with encoding
    fclose(file);
    file = fopen(filename, "r");

    if (has_header) {
        fgets(line, sizeof(line), file);  // Skip header
    }

    // Allocate temporary dataset (we don't know n_classes yet)
    double** data = (double**)malloc(n_samples * sizeof(double*));
    int* labels = (int*)malloc(n_samples * sizeof(int));

    for (int i = 0; i < n_samples; i++) {
        data[i] = (double*)malloc(n_features * sizeof(double));
    }

    int row_idx = 0;
    while (fgets(line, sizeof(line), file) && row_idx < n_samples) {
        char line_copy[10000];
        strcpy(line_copy, line);

        char* token = strtok(line_copy, ",");
        int col_idx = 0;
        int feat_idx = 0;
        char* label_str = NULL;

        while (token != NULL && col_idx < col_info->n_columns) {
            trim_whitespace(token);

            if (col_idx == col_info->label_col_idx) {
                // This is the label
                label_str = token;
            } else {
                // This is a feature
                data[row_idx][feat_idx] = encode_categorical_feature(feat_enc, feat_idx, token);
                feat_idx++;
            }

            col_idx++;
            token = strtok(NULL, ",");
        }

        // Encode label
        if (label_str != NULL) {
            labels[row_idx] = encode_label(label_enc, label_str);
        }

        row_idx++;

        // Progress update for large files
        if (row_idx % 100000 == 0) {
            printf("  Loaded %d/%d rows (%.1f%%)\r",
                   row_idx, n_samples, (float)row_idx / n_samples * 100.0f);
            fflush(stdout);
        }
    }

    if (n_samples >= 100000) {
        printf("\n");
    }

    fclose(file);

    // Create final dataset
    Dataset* dataset = (Dataset*)malloc(sizeof(Dataset));
    dataset->data = data;
    dataset->labels = labels;
    dataset->n_samples = n_samples;
    dataset->n_features = n_features;
    dataset->n_classes = label_enc->n_classes;

    // Output results
    *label_enc_out = label_enc;
    *feat_enc_out = feat_enc;
    *col_info_out = col_info;

    return dataset;
}

// Print dataset statistics
void print_dataset_info(Dataset* dataset) {
    printf("Dataset Information:\n");
    printf("  Samples: %d\n", dataset->n_samples);
    printf("  Features: %d\n", dataset->n_features);
    printf("  Classes: %d\n", dataset->n_classes);
    
    // Count samples per class
    int* class_counts = (int*)calloc(dataset->n_classes, sizeof(int));
    for (int i = 0; i < dataset->n_samples; i++) {
        class_counts[dataset->labels[i]]++;
    }
    
    printf("  Class distribution:\n");
    for (int i = 0; i < dataset->n_classes; i++) {
        printf("    Class %d: %d samples\n", i, class_counts[i]);
    }
    
    free(class_counts);
}

/***************BOOTSTRAP SAMPLING***************/ 

// Create bootstrap sample from original dataset
Dataset* create_bootstrap_sample(Dataset* original, unsigned int seed) {
    srand(seed);
    
    Dataset* bootstrap = allocate_dataset(original->n_samples, 
                                          original->n_features,
                                          original->n_classes);
    
    for (int i = 0; i < original->n_samples; i++) {
        int idx = rand() % original->n_samples;
        
        // Copy sample
        for (int j = 0; j < original->n_features; j++) {
            bootstrap->data[i][j] = original->data[idx][j];
        }
        bootstrap->labels[i] = original->labels[idx];
    }
    
    return bootstrap;
}

/*************** DECISION TREE FUNCTIONS ***************/

// Calculate Gini impurity
double calculate_gini_impurity(int* labels, int n_samples, int n_classes) {
    if (n_samples == 0) return 0.0;
    
    int* class_counts = (int*)calloc(n_classes, sizeof(int));
    
    for (int i = 0; i < n_samples; i++) {
        class_counts[labels[i]]++;
    }
    
    double gini = 1.0;
    for (int i = 0; i < n_classes; i++) {
        double prob = (double)class_counts[i] / n_samples;
        gini -= prob * prob;
    }
    
    free(class_counts);
    return gini;
}

// Find majority class
int find_majority_class(int* labels, int n_samples, int n_classes) {
    int* class_counts = (int*)calloc(n_classes, sizeof(int));
    
    for (int i = 0; i < n_samples; i++) {
        class_counts[labels[i]]++;
    }
    
    int max_count = 0;
    int majority_class = 0;
    for (int i = 0; i < n_classes; i++) {
        if (class_counts[i] > max_count) {
            max_count = class_counts[i];
            majority_class = i;
        }
    }
    
    free(class_counts);
    return majority_class;
}

// Check if all labels are the same
int all_same_class(int* labels, int n_samples) {
    if (n_samples == 0) return 1;
    
    int first_label = labels[0];
    for (int i = 1; i < n_samples; i++) {
        if (labels[i] != first_label) return 0;
    }
    return 1;
}

// Split data based on feature and threshold
void split_data(double** data, int* labels, int n_samples, int n_features,
                int feature_idx, double threshold,
                int** left_indices, int* n_left,
                int** right_indices, int* n_right) {
    
    // Count left and right samples
    *n_left = 0;
    *n_right = 0;
    for (int i = 0; i < n_samples; i++) {
        if (data[i][feature_idx] <= threshold) {
            (*n_left)++;
        } else {
            (*n_right)++;
        }
    }
    
    // Allocate indices arrays
    *left_indices = (int*)malloc(*n_left * sizeof(int));
    *right_indices = (int*)malloc(*n_right * sizeof(int));
    
    // Fill indices
    int left_idx = 0, right_idx = 0;
    for (int i = 0; i < n_samples; i++) {
        if (data[i][feature_idx] <= threshold) {
            (*left_indices)[left_idx++] = i;
        } else {
            (*right_indices)[right_idx++] = i;
        }
    }
}

// Find best split for a feature
void find_best_split_for_feature(double** data, int* labels, int* indices,
                                  int n_samples, int n_features, int n_classes,
                                  int feature_idx,
                                  double* best_threshold, double* best_gain) {

    *best_threshold = 0.0;
    *best_gain = -1.0;

    // Collect node labels for parent impurity
    int* node_labels = (int*)malloc(n_samples * sizeof(int));
    for (int i = 0; i < n_samples; i++) {
        node_labels[i] = labels[indices[i]];
    }

    double parent_gini = calculate_gini_impurity(node_labels, n_samples, n_classes);

    // Get unique values for this feature (simplified: use sample values)
    for (int i = 0; i < n_samples; i++) {
        double threshold = data[indices[i]][feature_idx];

        // Count left and right samples and collect labels
        int n_left = 0, n_right = 0;

        for (int j = 0; j < n_samples; j++) {
            if (data[indices[j]][feature_idx] <= threshold) {
                n_left++;
            } else {
                n_right++;
            }
        }

        if (n_left == 0 || n_right == 0) {
            continue;
        }

        // Allocate and fill label arrays for left and right splits
        int* left_labels = (int*)malloc(n_left * sizeof(int));
        int* right_labels = (int*)malloc(n_right * sizeof(int));

        int left_idx = 0, right_idx = 0;
        for (int j = 0; j < n_samples; j++) {
            if (data[indices[j]][feature_idx] <= threshold) {
                left_labels[left_idx++] = labels[indices[j]];
            } else {
                right_labels[right_idx++] = labels[indices[j]];
            }
        }

        // Calculate Gini impurity for split
        double left_gini = calculate_gini_impurity(left_labels, n_left, n_classes);
        double right_gini = calculate_gini_impurity(right_labels, n_right, n_classes);

        double weighted_gini = ((double)n_left / n_samples) * left_gini +
                               ((double)n_right / n_samples) * right_gini;

        double gain = parent_gini - weighted_gini;

        if (gain > *best_gain) {
            *best_gain = gain;
            *best_threshold = threshold;
        }

        free(left_labels);
        free(right_labels);
    }

    free(node_labels);
}

// Find best split among random subset of features
void find_best_split(double** data, int* labels, int* indices,
                     int n_samples, int n_features, int n_classes,
                     int max_features,
                     int* best_feature, double* best_threshold, double* best_gain) {
    
    *best_feature = -1;
    *best_threshold = 0.0;
    *best_gain = -1.0;
    
    // Randomly select features
    int* features = (int*)malloc(n_features * sizeof(int));
    for (int i = 0; i < n_features; i++) {
        features[i] = i;
    }
    
    // Shuffle features (Fisher-Yates)
    for (int i = n_features - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int temp = features[i];
        features[i] = features[j];
        features[j] = temp;
    }
    
    // Consider only max_features
    int n_features_to_consider = (max_features < n_features) ? max_features : n_features;
    
    for (int i = 0; i < n_features_to_consider; i++) {
        int feature_idx = features[i];
        
        double threshold, gain;
        find_best_split_for_feature(data, labels, indices, n_samples, n_features,
                                     n_classes, feature_idx, &threshold, &gain);
        
        if (gain > *best_gain) {
            *best_gain = gain;
            *best_threshold = threshold;
            *best_feature = feature_idx;
        }
    }
    
    free(features);
}

// Create leaf node
TreeNode* create_leaf_node(int prediction, int n_samples) {
    TreeNode* node = (TreeNode*)malloc(sizeof(TreeNode));
    node->is_leaf = 1;
    node->prediction = prediction;
    node->n_samples = n_samples;
    node->feature_index = -1;
    node->threshold = 0.0;
    node->left = NULL;
    node->right = NULL;
    return node;
}

// Create internal node
TreeNode* create_internal_node(int feature_index, double threshold) {
    TreeNode* node = (TreeNode*)malloc(sizeof(TreeNode));
    node->is_leaf = 0;
    node->feature_index = feature_index;
    node->threshold = threshold;
    node->prediction = -1;
    node->n_samples = 0;
    node->left = NULL;
    node->right = NULL;
    return node;
}

// Build decision tree recursively
TreeNode* build_tree(double** data, int* labels, int* indices,
                     int n_samples, int n_features, int n_classes,
                     int current_depth, int max_depth, int min_samples_split,
                     int max_features) {
    
    // Stopping criteria
    if (current_depth >= max_depth || n_samples < min_samples_split || 
        all_same_class(labels, n_samples)) {
        int* node_labels = (int*)malloc(n_samples * sizeof(int));
        for (int i = 0; i < n_samples; i++) {
            node_labels[i] = labels[indices[i]];
        }
        int prediction = find_majority_class(node_labels, n_samples, n_classes);
        free(node_labels);
        return create_leaf_node(prediction, n_samples);
    }
    
    // Find best split
    int best_feature;
    double best_threshold, best_gain;
    find_best_split(data, labels, indices, n_samples, n_features, n_classes,
                    max_features, &best_feature, &best_threshold, &best_gain);
    
    // If no good split found, create leaf
    if (best_feature == -1 || best_gain <= 0.0) {
        int* node_labels = (int*)malloc(n_samples * sizeof(int));
        for (int i = 0; i < n_samples; i++) {
            node_labels[i] = labels[indices[i]];
        }
        int prediction = find_majority_class(node_labels, n_samples, n_classes);
        free(node_labels);
        return create_leaf_node(prediction, n_samples);
    }
    
    // Split data
    int* left_indices = (int*)malloc(n_samples * sizeof(int));
    int* right_indices = (int*)malloc(n_samples * sizeof(int));
    int n_left = 0, n_right = 0;
    
    for (int i = 0; i < n_samples; i++) {
        int idx = indices[i];
        if (data[idx][best_feature] <= best_threshold) {
            left_indices[n_left++] = idx;
        } else {
            right_indices[n_right++] = idx;
        }
    }
    
    // Create internal node
    TreeNode* node = create_internal_node(best_feature, best_threshold);
    
    // Recursively build subtrees
    if (n_left > 0) {
        node->left = build_tree(data, labels, left_indices, n_left, n_features,
                                n_classes, current_depth + 1, max_depth,
                                min_samples_split, max_features);
    }
    
    if (n_right > 0) {
        node->right = build_tree(data, labels, right_indices, n_right, n_features,
                                 n_classes, current_depth + 1, max_depth,
                                 min_samples_split, max_features);
    }
    
    free(left_indices);
    free(right_indices);
    
    return node;
}

// Predict single sample with a tree
int predict_tree(TreeNode* tree, double* sample) {
    if (tree->is_leaf) {
        return tree->prediction;
    }
    
    if (sample[tree->feature_index] <= tree->threshold) {
        return predict_tree(tree->left, sample);
    } else {
        return predict_tree(tree->right, sample);
    }
}

// Free tree memory
void free_tree(TreeNode* tree) {
    if (tree == NULL) return;
    
    if (!tree->is_leaf) {
        free_tree(tree->left);
        free_tree(tree->right);
    }
    
    free(tree);
}

/*************** RANDOM FOREST FUNCTIONS ***************/

// Create Random Forest
RandomForest* create_random_forest(int n_trees, int max_depth, 
                                    int min_samples_split, int max_features) {
    RandomForest* forest = (RandomForest*)malloc(sizeof(RandomForest));
    forest->n_trees = n_trees;
    forest->max_depth = max_depth;
    forest->min_samples_split = min_samples_split;
    forest->max_features = max_features;
    forest->trees = (TreeNode**)malloc(n_trees * sizeof(TreeNode*));
    
    for (int i = 0; i < n_trees; i++) {
        forest->trees[i] = NULL;
    }
    
    return forest;
}

// Train Random Forest
void train_random_forest(RandomForest* forest, Dataset* dataset) {
    printf("\nTraining Random Forest...\n");
    printf("  Number of trees: %d\n", forest->n_trees);
    printf("  Max depth: %d\n", forest->max_depth);
    printf("  Min samples split: %d\n", forest->min_samples_split);
    printf("  Max features per split: %d\n\n", forest->max_features);
    
    clock_t start_time = clock();
    
    for (int i = 0; i < forest->n_trees; i++) {
        // Create bootstrap sample
        unsigned int seed = 42 + i;  // Different seed for each tree
        Dataset* bootstrap = create_bootstrap_sample(dataset, seed);
        
        // Create indices array
        int* indices = (int*)malloc(bootstrap->n_samples * sizeof(int));
        for (int j = 0; j < bootstrap->n_samples; j++) {
            indices[j] = j;
        }
        
        // Build tree
        forest->trees[i] = build_tree(bootstrap->data, bootstrap->labels, indices,
                                      bootstrap->n_samples, bootstrap->n_features,
                                      bootstrap->n_classes, 0, forest->max_depth,
                                      forest->min_samples_split, forest->max_features);
        
        free(indices);
        free_dataset(bootstrap);
        
        if ((i + 1) % 10 == 0 || i == forest->n_trees - 1) {
            printf("  Trained %d/%d trees\r", i + 1, forest->n_trees);
            fflush(stdout);
        }
    }
    
    clock_t end_time = clock();
    double training_time = ((double)(end_time - start_time)) / CLOCKS_PER_SEC;
    
    printf("\n\nTraining completed in %.2f seconds\n", training_time);
    printf("Average time per tree: %.4f seconds\n", training_time / forest->n_trees);
}

// Predict with Random Forest
int predict_random_forest(RandomForest* forest, double* sample, int n_classes) {
    int* votes = (int*)calloc(n_classes, sizeof(int));
    
    for (int i = 0; i < forest->n_trees; i++) {
        int prediction = predict_tree(forest->trees[i], sample);
        votes[prediction]++;
    }
    
    int max_votes = 0;
    int final_prediction = 0;
    for (int i = 0; i < n_classes; i++) {
        if (votes[i] > max_votes) {
            max_votes = votes[i];
            final_prediction = i;
        }
    }
    
    free(votes);
    return final_prediction;
}

// Evaluate Random Forest on dataset
double evaluate_random_forest(RandomForest* forest, Dataset* dataset) {
    int correct = 0;
    
    for (int i = 0; i < dataset->n_samples; i++) {
        int prediction = predict_random_forest(forest, dataset->data[i], 
                                               dataset->n_classes);
        if (prediction == dataset->labels[i]) {
            correct++;
        }
    }
    
    return (double)correct / dataset->n_samples;
}

// Free Random Forest
void free_random_forest(RandomForest* forest) {
    for (int i = 0; i < forest->n_trees; i++) {
        free_tree(forest->trees[i]);
    }
    free(forest->trees);
    free(forest);
}

int main(int argc, char** argv) {
    printf("======================================================================\n");
    printf("  RANDOM FOREST CLASSIFIER (SEQUENCIAL Implementation)\n");
    printf("  Works with any CSV dataset\n");
    printf("======================================================================\n");

    // Check for CSV file argument
    if (argc < 2) {
        printf("\nUsage: %s <csv_file> [n_trees] [max_depth]\n", argv[0]);
        printf("\nParameters:\n");
        printf("  csv_file   : Path to CSV file (required)\n");
        printf("  n_trees    : Number of trees (default: 100)\n");
        printf("  max_depth  : Maximum tree depth (default: 10)\n");
        printf("\nFeatures:\n");
        printf("  - Auto-detects and encodes string labels\n");
        printf("  - Handles categorical features automatically\n");
        printf("  - Detects header rows\n");
        printf("  - Auto-detects label column\n");
        printf("  - Works with binary and multi-class problems\n");
        printf("\nExamples:\n");
        printf("  %s churn_1M.csv 50 10\n", argv[0]);
        printf("  %s data.csv 100 15\n", argv[0]);
        printf("  %s test_iris.csv 10 5\n", argv[0]);
        return 1;
    }

    const char* csv_filename = argv[1];

    // Default parameters
    int n_trees = 100;
    int max_depth = 10;
    int min_samples_split = 2;

    // Parse optional command-line arguments
    if (argc >= 3) {
        n_trees = atoi(argv[2]);
        if (n_trees < 1) {
            printf("Error: Number of trees must be at least 1\n");
            return 1;
        }
    }
    if (argc >= 4) {
        max_depth = atoi(argv[3]);
        if (max_depth < 1) {
            printf("Error: Max depth must be at least 1\n");
            return 1;
        }
    }

    // Load dataset with loader
    LabelEncoder* label_enc = NULL;
    FeatureEncoder* feat_enc = NULL;
    ColumnInfo* col_info = NULL;

    Dataset* dataset = load_csv(csv_filename, &label_enc, &feat_enc, &col_info);
    if (dataset == NULL) {
        printf("Error: Failed to load dataset\n");
        return 1;
    }

    // Validate dataset
    if (dataset->n_samples < 10) {
        printf("Error: Dataset too small (minimum 10 samples required)\n");
        return 1;
    }
    if (dataset->n_features < 1) {
        printf("Error: No features detected in dataset\n");
        return 1;
    }
    if (dataset->n_classes < 2) {
        printf("Error: At least 2 classes required for classification\n");
        return 1;
    }

    // Print label information
    print_label_encoder_info(label_enc, dataset->n_samples);

    print_dataset_info(dataset);

    // Calculate max_features (square root of features)
    int max_features = (int)sqrt(dataset->n_features);
    if (max_features < 1) max_features = 1;

    // Split into train/test (80/20)
    int n_train = (int)(dataset->n_samples * 0.8);
    int n_test = dataset->n_samples - n_train;

    Dataset* train_data = allocate_dataset(n_train, dataset->n_features, dataset->n_classes);
    Dataset* test_data = allocate_dataset(n_test, dataset->n_features, dataset->n_classes);

    for (int i = 0; i < n_train; i++) {
        for (int j = 0; j < dataset->n_features; j++) {
            train_data->data[i][j] = dataset->data[i][j];
        }
        train_data->labels[i] = dataset->labels[i];
    }

    for (int i = 0; i < n_test; i++) {
        for (int j = 0; j < dataset->n_features; j++) {
            test_data->data[i][j] = dataset->data[n_train + i][j];
        }
        test_data->labels[i] = dataset->labels[n_train + i];
    }

    printf("\nTrain set: %d samples\n", n_train);
    printf("Test set: %d samples\n", n_test);

    // Create and train Random Forest
    RandomForest* forest = create_random_forest(n_trees, max_depth,
                                                 min_samples_split, max_features);
    train_random_forest(forest, train_data);

    // Evaluate on training set
    printf("\n=== Evaluation ===\n");
    double train_accuracy = evaluate_random_forest(forest, train_data);
    printf("Training Accuracy: %.2f%%\n", train_accuracy * 100);

    // Evaluate on test set
    double test_accuracy = evaluate_random_forest(forest, test_data);
    printf("Test Accuracy: %.2f%%\n", test_accuracy * 100);

    // Cleanup
    free_dataset(dataset);
    free_dataset(train_data);
    free_dataset(test_data);
    free_random_forest(forest);
    free_label_encoder(label_enc);
    free_feature_encoder(feat_enc);

    // Free column info
    if (col_info != NULL) {
        if (col_info->column_names != NULL) {
            for (int i = 0; i < col_info->n_columns; i++) {
                free(col_info->column_names[i]);
            }
            free(col_info->column_names);
        }
        free(col_info);
    }

    printf("\n======================================================================\n");
    printf("  Training completed successfully!\n");
    printf("======================================================================\n");

    return 0;
}