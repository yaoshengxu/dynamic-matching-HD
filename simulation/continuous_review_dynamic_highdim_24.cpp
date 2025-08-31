// 24-D (II) model continuous-review policy
#include <iostream>
#include <vector>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <queue>
#include <cmath>
#include <limits>
#include <algorithm>
#include <cstdlib>
#include <ctime>
#include <set>
#include <numeric>
#include <chrono>
#include <random>
#include <utility>
#include <iomanip>  // For setprecision
#include "cppflow/include/cppflow/model.h"
#include "cppflow/include/cppflow/tensor.h"


using namespace std;

int num_simulations = 30;
// Global constants and variables input 
double Horizon_t =1000;
double n = 100; 

double T_0 = Horizon_t * 0.8;   // time after which is considered as steady-state

// // Benchmark policy  // //
//string policy = "greedy";
//string policy = "greedyBasic";
//string policy = "FCFS"; 
//string policy = "LQFS";

// // our policy // //
string policy = "continuousPolicy";   
bool dynamic = false;       // false: our policy; true: our policy (further updates)

int dynamic_count = 0; 
int static_count = 0;
bool showstep = false;       // print steps for debugging
bool trackDecision = false;   // track the matching decision

vector<vector<int>> queueRecord = {{}, {}, {}, {}, {}, {}, {}, {}}; // record queue length
double s = 100;   // record queue every s time units
double rho = 1;     // sysgtem load 
double r = 0.01;   // interest rate
const double INF = numeric_limits<double>::infinity();
int I;  // total number of classes
int J; // total number of activities 
double epsilon = 0.05;  // rounding parameter

// manually setup for stability
int L = 12;  // number of first classes
const int consI = 24; // equal to I 

vector<double> arrivalRates = {3.0, 2.0, 3.0, 4.0, 3.0, 2.0, 3.0, 4.0, 3.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 3.0, 4.0, 3.0, 2.0, 3.0, 4.0, 3.0, 2.0, 3.0}; // Interarrival rates
vector<double> renegeRates = {0.094, 0.146, 0.061, 0.177, 0.082, 0.143, 0.053, 0.049, 0.163, 0.1, 0.083, 0.146, 0.193, 0.062, 0.141, 0.104, 0.146, 0.2, 0.041, 0.151, 0.094, 0.142, 0.174, 0.03}; // Reneging rates gamma
vector<double> renegeCost = {7.1, 18.2, 11.9, 10.9, 4.2, 4.9, 0.6, 15.7, 11.1, 7.4, 19.8, 9.2, 5.6, 16.3, 11.5, 16.4, 6.5, 8.9, 16.0, 9.1, 13.8, 15.1, 11.3, 13.1}; // Reneging cost a
vector<double> v = {2.0, 4.0, 8.0, 9.0, 8.0, 4.0, 2.0, 2.0, 4.0, 8.0, 9.0, 8.0, 4.0, 2.0, 2.0, 4.0, 8.0, 9.0, 8.0, 4.0, 2.0, 2, 2, 2, 2.0, 4.0, 2.0, 6.0, 2.0, 2.0, 4.0, 2.0, 2.0, 4.0, 2.0, 6.0, 2.0, 2.0, 4.0, 2.0, 2.0, 4.0, 2.0, 6.0, 2.0, 2.0, 4.0, 2.0};  // Matching value
vector<double> h = {11.2, 12.9, 9.6, 3.5, 0.0, 19.5, 11.4, 1.3, 8.0, 0.9, 15.3, 19.6, 2.0, 1.0, 0.6, 10.2, 15.6, 3.9, 3.8, 14.2, 19.6, 18.8, 12.8, 18.4}; // Holding cost
vector<double> x = {3.0, 1.0, 1.0, 2.0, 1.0, 1.0, 3.0, 3.0, 1.0, 1.0, 2.0, 1.0, 1.0, 3.0, 3.0, 1.0, 1.0, 2.0, 1.0, 1.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; // optimal solution 
//
int num_basic = std::count_if(x.begin(), x.end(), [](double val) {
    return std::fabs(val) > 1e-8;
});
double spp_value = 0; 
double T = 0, last_T = 0, cumHoldingCost = 0, cumMatchValue = 0, cumRenegeCost = 0; 
double ndCumHoldingCost = 0, ndCumMatchValue = 0, ndCumRenegeCost = 0;
vector<int> N, M, D; // Customers generated, exited, and average system time

vector<vector<int>> N_neo; // record number of matches 
vector<vector<int>> N_neo_neg; // record number of matches 
vector<vector<double>> aveMatchCount; // average recorded number of matches 
vector<vector<double>> aveMatchCountNeg; // average recorded number of matches 
vector<vector<int>> matchMap; 
vector<vector<int>> matchMapBasic;
vector<vector<int>> matchOrder;
vector<vector<double>> matchValue;
vector<unordered_map<int, double>> matchValueMap; // for our policy, map from participant classes to matching values
vector<vector<int>> joinClass;
std::vector<double> time_log;
std::vector<int> queue_log;

//vector<vector<double>> matchValueBasic; 
vector<vector<double>> renegeTimeList;  // Assuming renegeTimeList is a vector of vectors for reneging feature
vector<double> uFunOrdered;

vector<vector<double>> R = {
    {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0}
};

double b = 1;
// our policy model input path
string file_path_pre = "DriftControl_sync_hd24/";
string file_path_post = "RBMDiscount_matchingControl_none_100_100100_0.1_0.01_0.1_0.1_64_80000_dimQA=2448_256_elu_100_0.094_11.2_7.1_grad"; 
string file_path = file_path_pre+"saved_models/"+file_path_post;

// Class definitions
class CUSTOMER {
    public:
        int category;
        double arrivalTime, committedTime, renegeTime;
    
        // Default constructor
        CUSTOMER() : category(-1), arrivalTime(-1), committedTime(-1), renegeTime(-1) {}
    
        // Parameterized constructor
        CUSTOMER(int cat) : category(cat), arrivalTime(-1), committedTime(-1), renegeTime(-1) {}
    
        // Getter for customer type (category)
        int getType() const {
            return category;
        }
    
        // Setter for arrival time
        void setArrival(double time) {
            arrivalTime = time;
        }
    
        // Getter for arrival time
        double getArrival() const {
            return arrivalTime;
        }
    
        // Setter for reneging time
        void setRenege(double time) {
            renegeTime = time;
        }
    
        // Getter for reneging time
        double getRenege() const {
            return renegeTime;
        }
    };
    
    class FIFOQUEUE {
    public:
        queue<CUSTOMER> q;
        int size;
    
        FIFOQUEUE() : size(0) {}
    
        void joinQueue(CUSTOMER customer) {
            q.push(customer);
            size++;
        }
    
        CUSTOMER commitQueue() {
            if (size > 0) {
                CUSTOMER committedCustomer = q.front();
                q.pop();
                size--;
                return committedCustomer;
            }
            return CUSTOMER(-1); // Return an invalid customer if queue is empty
        }
    
        int getSize() {
            return size;
        }
    };
    
    // Global variables and structures
    vector<CUSTOMER> Customers;
    vector<FIFOQUEUE> Queues;
    vector<pair<CUSTOMER, double>> q; // Event queue
    
    double exponential(double rate, mt19937& generator) {
        exponential_distribution<double> exp_distribution(rate);  // Create distribution for the rate
        return exp_distribution(generator);  // Return a generated random number
    }
    
    // Generate interarrival time
    double arrival(int customerType, mt19937& generator) {
        if (arrivalRates[customerType] == 0) {
            return INF;
        }
        return exponential(arrivalRates[customerType], generator);
    }
    
    // Generate reneging time
    double renege(int customerType, mt19937& generator) {
        return exponential(renegeRates[customerType], generator);
    }
    
    // Determine the next event to occur
    int nextEvent() {
        int index = -1;
        double minval = INF;
        for (int i = 0; i < I+I; ++i) {
            //cout << "class " << i << endl;
            //cout << "nextArrivalTime: " << q[i].second << endl;
            if (q[i].second < minval && q[i].second >= 0) {
                minval = q[i].second;
                index = i;
            }
        }
        return index;
    }
    
    // Event completion
    void eventComplete(int index) {
        last_T = T;
        T = q[index].second;
        q[index] = make_pair(CUSTOMER(-1), -1);
        //cout << "Current T: " << T << endl; 
    }
    
    // Clock tick (generate next customer)
    void clockTick(int k, mt19937& generator, vector<vector<double>>& renegeTimeList) {
        if (q[k].second == -1) {
            q[k].second = T + arrival(k, generator);
            q[k].first = CUSTOMER(k);
            q[k].first.setArrival(q[k].second);
            double renegeTime = q[k].second + renege(k, generator); 
            q[k].first.setRenege(renegeTime);
        }
    }
    
    // set up the next reneging time 
    void renegeClockTick(int k, mt19937& generator, vector<vector<double>>& renegeTimeList){
        int renegeType = k + I; 
        if (!renegeTimeList[k].empty()) {
            auto min_it = std::min_element(renegeTimeList[k].begin(), renegeTimeList[k].end());
            // Compute the index from the iterator
            int min_index = std::distance(renegeTimeList[k].begin(), min_it);
            q[renegeType].second = renegeTimeList[k][min_index]; //reneging time adding from arrival time: if new reneging time is earlier, simply overwrite 
            //q[renegeType].first = q[k].first;
            //q[renegeType].first.setRenege(q[renegeType].second);
        } else {
            q[renegeType] = make_pair(CUSTOMER(-1), -1);
        }
    }
    
    // // record queue
    // void recordQueue(){
    //     if (static_cast<int>(T/s) != static_cast<int>(last_T/s)) {
    //         for (int i = 0; i < I; ++i) {
    //             queueRecord[i].push_back(N[i]-M[i]); 
    //         }
            
    //     }
    // } 
    
    // For NN model inplementation 
    class ModelPredictor {
    public:
        // Constructor that loads the model once for reuse
        ModelPredictor(const std::string& model_path)
            : model(model_path) {
        }
    
        std::vector<double> predict(const std::vector<float>& input_data, const std::vector<std::vector<double>>& R, const std::vector<double>& v) {
            // Convert input_data from int to float (no padding needed)
            std::vector<float> input_float(input_data.begin(), input_data.end());
    
            // Create input tensor with shape [1, I] for the model
            cppflow::tensor input_tensor(input_float, {1, I});
            // Run prediction
            cppflow::tensor output_tensor;
            try {
                output_tensor = model({
                    {"serving_default_inputs", input_tensor}  // Use the exact input tensor name
                }, {
                    "StatefulPartitionedCall"  // Use the exact output tensor name
                })[0];
            } catch (const std::runtime_error& e) {
                std::cerr << "Error during model inference: " << e.what() << std::endl;
                throw;
            }
    
            // Process output
            std::vector<double> G = output_tensor.get_data<double>();
    
            // Perform matrix-vector multiplication G @ R + v
            std::vector<double> result(v.size(), 0.0);
            for (size_t j = 0; j < R[0].size(); ++j) {
                for (size_t i = 0; i < R.size(); ++i) {
                    result[j] += G[i] * R[i][j];
                }
                result[j] += v[j];
            }
    
            return result;
        }
    
    private:
        cppflow::model model;
    };
    
    vector<double> nnModelOutput(array<int,consI>&queueList, map<array<int, consI>, vector<double>>& gradMap, ModelPredictor& predictor){
        vector<double> output;
        vector<float> queueListDouble;
        queueListDouble.resize(I, 0.0);
        for (int i=0; i< I; ++i){
            //cout<< "queue" << i <<":"<<queueList[i]<<endl;
            queueListDouble[i] = queueList[i]/static_cast<float>(sqrt(n));
            //cout<< "queue after " << i <<":"<<queueListDouble[i]<< endl;
        }
        // search if it has been calculated before to reducing the time of calling NN model
        if (gradMap.find(queueList) == gradMap.end()) {
            output = predictor.predict(vector<float>(queueListDouble.begin(), queueListDouble.end()), R, v);
            gradMap[queueList] = output;
        } else {
            output = gradMap[queueList];
        }
    
        // if (showstep){
        // for (int j = 0; j < J; ++j) {
        //     if (output[j] < 0) {
        //     cout << "Total grad U: " << endl;
        //     cout << output[j];
        //     if (j < J - 1) {
        //         cout << ", ";  // Add comma between elements
        //     }
        //     cout << endl;
        // }
        // }
        // }
        return output;
    }
    

    // Greedy matching route
    CUSTOMER greedyMatchingRoute(CUSTOMER customer, vector<int>& availableIndices) {
        int customerIndex = customer.getType();  // Get the type of the current customer
        vector<int> curMatchMap;                 // Vector to store matching indices
        vector<double> curMatchValue;            // Vector to store matching values
    
        // Check bounds for matchMap and matchValue
        if (customerIndex >= matchMap.size() || customerIndex >= matchValue.size()) {
            cerr << "Error: customerIndex out of bounds in matchMap or matchValue." << endl;
            return CUSTOMER();  // Return default values to avoid crash
        }
    
        // Loop over available indices to populate curMatchMap and curMatchValue
        for (int i : availableIndices) {
            if (i >= matchMap[customerIndex].size() || i >= matchValue[customerIndex].size()) {
                cerr << "Error: availableIndices out of bounds in matchMap or matchValue." << endl;
                continue;  // Skip invalid indices
            }
            //cout << "class: "<< customerIndex+1 << ", possile match: " << matchMap[customerIndex][i]+1 << " ,match value: " << matchValue[customerIndex][i]<< endl;
            curMatchMap.push_back(matchMap[customerIndex][i]);       // Get match indices from matchMap
            curMatchValue.push_back(matchValue[customerIndex][i]);   // Get corresponding match values
        }
    
        if (curMatchValue.empty()) {
            cerr << "Error: No valid match values found." << endl;
            return CUSTOMER();  // Return default if no match is found
        }
    
        // Find the best match by selecting the index of the maximum match value
        int matchActivityType = max_element(curMatchValue.begin(), curMatchValue.end()) - curMatchValue.begin();
        double curValue = curMatchValue[matchActivityType];          // Extract the maximum match value
        //cout << "curValue: "<< curValue << endl;
        int matchCustomerIndex = curMatchMap[matchActivityType];     // Get the customer index corresponding to the best match
    
        // Check bounds for matchCustomerIndex
        if (matchCustomerIndex >= Customers.size()) {
            cerr << "Error: matchCustomerIndex out of bounds in Customers." << endl;
            return CUSTOMER();  // Return default values to avoid crash
        }
    
        // Update the N_neo matrix with the matched customer pair (assumed tracking)
        int smallIndex = min(customerIndex, matchCustomerIndex);
        int largeIndex = max(customerIndex, matchCustomerIndex);
    
        // Check bounds for N_neo
        if (smallIndex >= N_neo.size() || largeIndex - L >= N_neo[smallIndex].size()) {
            cerr << "Error: Index out of bounds in N_neo." << endl;
            return CUSTOMER();
        }
        cumMatchValue += curValue * exp(-T* r);
        if (T>T_0){
            ndCumMatchValue += curValue;
        }
        N_neo[smallIndex][largeIndex - L]++;  // Safe access to N_neo
    
        // Return a pair consisting of the matched customer and the matching value
        return Customers[matchCustomerIndex];
    }
    
    
    // Greedy basic matching route
    CUSTOMER greedyBasicMatchingRoute(CUSTOMER customer, vector<int>& availableIndices) {
        int customerIndex = customer.getType();  // Get the type of the current customer
        vector<int> curMatchMap;                 // Vector to store matching indices
        vector<double> curMatchValue;            // Vector to store matching values
    
        // Check bounds for matchMap and matchValue
        if (customerIndex >= matchMapBasic.size() || customerIndex >= matchValue.size()) {
            cerr << "Error: customerIndex out of bounds in matchMap or matchValue." << endl;
            return CUSTOMER();  // Return default values to avoid crash
        }
    
        // Loop over available indices to populate curMatchMap and curMatchValue
        for (int i : availableIndices) {
            if (i >= matchMapBasic[customerIndex].size() || i >= matchValue[customerIndex].size()) {
                cerr << "Error: availableIndices out of bounds in matchMap or matchValue." << endl;
                continue;  // Skip invalid indices
            }
            //cout << "class: "<< customerIndex+1 << ", possile match: " << matchMapBasic[customerIndex][i] +1 << endl;

            curMatchMap.push_back(matchMapBasic[customerIndex][i]);       // Get match indices from matchMap
            curMatchValue.push_back(matchValueMap[customerIndex][matchMapBasic[customerIndex][i]]);   // Get corresponding match values
            //cout<<  " ,match value: " << matchValueMap[customerIndex][matchMapBasic[customerIndex][i]]<< endl;
        }
    
        if (curMatchValue.empty()) {
            cerr << "Error: No valid match values found." << endl;
            return CUSTOMER();  // Return default if no match is found
        }
    
        // Find the best match by selecting the index of the maximum match value
        int matchActivityType = max_element(curMatchValue.begin(), curMatchValue.end()) - curMatchValue.begin();
        double curValue = curMatchValue[matchActivityType];          // Extract the maximum match value
        //cout<<  "curValue: " << curValue << endl;
        int matchCustomerIndex = curMatchMap[matchActivityType];     // Get the customer index corresponding to the best match
    
        // Check bounds for matchCustomerIndex
        if (matchCustomerIndex >= Customers.size()) {
            cerr << "Error: matchCustomerIndex out of bounds in Customers." << endl;
            return CUSTOMER();  // Return default values to avoid crash
        }
    
        // Update the N_neo matrix with the matched customer pair (assumed tracking)
        int smallIndex = min(customerIndex, matchCustomerIndex);
        int largeIndex = max(customerIndex, matchCustomerIndex);
    
        // Check bounds for N_neo
        if (smallIndex >= N_neo.size() || largeIndex - L >= N_neo[smallIndex].size()) {
            cerr << "Error: Index out of bounds in N_neo." << endl;
            return CUSTOMER();
        }
        cumMatchValue += curValue * exp(-T* r);
        if (T>T_0){
            ndCumMatchValue += curValue;
            }
        N_neo[smallIndex][largeIndex - L]++;  // Safe access to N_neo
    
        // Return a pair consisting of the matched customer and the matching value
        return Customers[matchCustomerIndex];
    }
    
    
    // FCFS matching route
    CUSTOMER FCFSMatchingRoute(const CUSTOMER& customer, vector<int>& availableIndices, vector<vector<double>>& arrivalTimeList) {
        int customerIndex = customer.getType();
    
        // Create curMatchMap and curMatchValue
        vector<int> curMatchMap;
        vector<double> curMatchValue;
        for (int index : availableIndices) {
            curMatchMap.push_back(matchMap[customerIndex][index]);
            curMatchValue.push_back(matchValue[customerIndex][index]);
        }
    
        // cout << "curMatchMap" << endl;
        // for (int i = 0; i < curMatchMap.size(); ++i) {
        //         cout << curMatchMap[i] << " ";  // Print each element in the inner vector
        //     }
        // cout << endl; 
    
        // cout << "curMatchValue" << endl;
        // for (int i = 0; i < curMatchValue.size(); ++i) {
        //         cout << curMatchValue[i] << " ";  // Print each element in the inner vector
        //     }
        // cout << endl; 
    
        // Create curArrivalList
        vector<vector<double>> curArrivalList(I);
        for (int i = 0; i < I; ++i) {
            if (arrivalTimeList[i].empty()) {
                curArrivalList[i].push_back(INF);  // No arrivals, so use infinity
            } else {
                curArrivalList[i] = arrivalTimeList[i];  // Copy arrival times
            }
            //cout << "curArrivalList[i]: " << curArrivalList[i][0] << endl;
        }
    
        // Find the earliest arrival in curMatchMap
        vector<double> earlyArrival;
        for (int i = 0; i < I; ++i) {
            if (find(curMatchMap.begin(), curMatchMap.end(), i) != curMatchMap.end()) {
                earlyArrival.push_back(curArrivalList[i][0]);
            }
        }
    
        // for (int i = 0; i < earlyArrival.size(); ++i) {
        //         cout << "earlyArrival[i]: " << earlyArrival[i] << endl; 
        // }
        // Get the index of the earliest arrival
        auto min_it = min_element(earlyArrival.begin(), earlyArrival.end());
        int matchActivityType = distance(earlyArrival.begin(), min_it);
        double curValue = curMatchValue[matchActivityType];
        //cout << "curValue: " << curValue << endl;
        int matchCustomerIndex = curMatchMap[matchActivityType];
        //cout << "matchCustomerIndex: " << matchCustomerIndex << endl;
    
        // Pop the first arrival time from both customer queues
        arrivalTimeList[customerIndex].erase(arrivalTimeList[customerIndex].begin());
        arrivalTimeList[matchCustomerIndex].erase(arrivalTimeList[matchCustomerIndex].begin());
    
        // Sort the customer indices
        int smallIndex = min(customerIndex, matchCustomerIndex);
        int largeIndex = max(customerIndex, matchCustomerIndex);
    
        // Update N_neo matrix
        cumMatchValue += curValue* exp(-T* r);
        if (T>T_0){
            ndCumMatchValue += curValue;
        }
        N_neo[smallIndex][largeIndex - L]++;
    
        // Return the matched customer and the matching value
        return Customers[matchCustomerIndex];
    }
    
    // Greedy matching route
    CUSTOMER LQFSMatchingRoute(CUSTOMER customer, vector<int>& availableIndices) {
        int customerIndex = customer.getType();  // Get the type of the current customer
        vector<int> curMatchMap;                 // Vector to store matching indices
        vector<double> curMatchQueue;            // Vector to store matching values
        int curQueue; 
        vector<double> curMatchValue;
    
        // Check bounds for matchMap and matchValue
        if (customerIndex >= matchMap.size() || customerIndex >= matchValue.size()) {
            cerr << "Error: customerIndex out of bounds in matchMap or matchValue." << endl;
            return CUSTOMER();  // Return default values to avoid crash
        }
    
        // Loop over available indices to populate curMatchMap and curMatchQueue
        for (int i : availableIndices) {
            if (i >= matchMap[customerIndex].size() || i >= matchValue[customerIndex].size()) {
                cerr << "Error: availableIndices out of bounds in matchMap or matchValue." << endl;
                continue;  // Skip invalid indices
            }
            curMatchMap.push_back(matchMap[customerIndex][i]);       // Get match indices from matchMap
            curMatchValue.push_back(matchValue[customerIndex][i]);
            curQueue = Queues[matchMap[customerIndex][i]].getSize();
            //cout << "class: " << i << ", curQueue: " << curQueue << endl;
            curMatchQueue.push_back(curQueue);   // Get corresponding match values
        }
    
        if (curMatchQueue.empty()) {
            cerr << "Error: No valid match values found." << endl;
            return CUSTOMER();  // Return default if no match is found
        }
    
        // Find the best match by selecting the index of the maximum match value
        int matchActivityType = max_element(curMatchQueue.begin(), curMatchQueue.end()) - curMatchQueue.begin();
        double curValue = curMatchValue[matchActivityType];          // Extract the maximum match value
        int matchCustomerIndex = curMatchMap[matchActivityType];     // Get the customer index corresponding to the best match
    
        // Check bounds for matchCustomerIndex
        if (matchCustomerIndex >= Customers.size()) {
            cerr << "Error: matchCustomerIndex out of bounds in Customers." << endl;
            return CUSTOMER();  // Return default values to avoid crash
        }
    
        // Update the N_neo matrix with the matched customer pair (assumed tracking)
        int smallIndex = min(customerIndex, matchCustomerIndex);
        int largeIndex = max(customerIndex, matchCustomerIndex);
    
        // Check bounds for N_neo
        if (smallIndex >= N_neo.size() || largeIndex - L >= N_neo[smallIndex].size()) {
            cerr << "Error: Index out of bounds in N_neo." << endl;
            return CUSTOMER();
        }
        cumMatchValue += curValue * exp(-T* r);
        if (T>T_0){
            ndCumMatchValue += curValue;
        }
        N_neo[smallIndex][largeIndex - L]++;  // Safe access to N_neo
    
        // Return a pair consisting of the matched customer and the matching value
        return Customers[matchCustomerIndex];
    }
        
    void printQueueLengths(const vector<int>& N, const vector<int>& M, int I) {
        cout << "Queue length now: [";
        for (int i = 0; i < I; ++i) {
            if (N[i] - M[i] < 0){
                cout << "QUEUE ERROR"<< endl;
                return; 
            }
            cout << (N[i] - M[i]);
            if (i < I - 1) {
                cout << ", ";  // Add comma between elements
            }
        }
        cout << "]_______________________" << endl;
    }
    
    // Simulation function
    tuple<double, double, double, double, double, double> simulate(double timeHorizon, string policy, mt19937& generator) {
        vector<vector<double>> arrivalTimeList;  // Assuming arrivalTimeList is a vector of vectors for FCFS
        vector<vector<double>> renegeTimeList;  // Assuming renegeTimeList is a vector of vectors for reneging feature
        array<int, consI> queueList;  // store the current queue length as a vector for our policy
        //unordered_map<std::vector<int>, std::vector<double>, VectorHash> gradMap;       // Define a unordered map with vector as key and vector as value
        map< array<int, consI>, std::vector<double>>  gradMap;
        ModelPredictor predictor(file_path); // Update path as needed
        arrivalTimeList.resize(I); 
        renegeTimeList.resize(I); 
        while (T < timeHorizon) {
            int nextEventIndex = nextEvent();
            //cout << "T: " << T << endl; 
            // time_log.push_back(T);
            // int currentTotalQueueLength = 0;
            // for (int i = 0; i < consI; ++i) {
            //     currentTotalQueueLength += Queues[i].getSize();  // Use actual queue sizes
            // }
            // queue_log.push_back(currentTotalQueueLength);
            //recordQueue();
            if (nextEventIndex == -1) {  // System is empty
                vector<double> firstArrivalTime(I, 0);
                for (int i = 0; i < I; ++i) {
                    clockTick(i, generator, renegeTimeList);
                    firstArrivalTime[i] = q[i].second;
                    if (showstep){
                    //cout << "firstArrivalTime: " << firstArrivalTime[i] << endl;
                    }
                }
                            
                int firstEventIndex = min_element(firstArrivalTime.begin(), firstArrivalTime.end()) - firstArrivalTime.begin();
                CUSTOMER customer = q[firstEventIndex].first;
                int customerType = customer.getType();
                Queues[customerType].joinQueue(customer);
    
                // when the arrival happens, add record of arrival and regene time to the TimeList
                arrivalTimeList[customerType].push_back(q[firstEventIndex].first.getArrival());
                renegeTimeList[customerType].push_back(q[firstEventIndex].first.getRenege());
    
                // after adding new reneging time, decide which one is the next possible leaving customer
                renegeClockTick(customerType, generator, renegeTimeList); 
    
                // move to the time of this event, reset q for next event  
                eventComplete(customerType);
                double deltaT = T - last_T;
                for (int i = 0; i < I; ++i) {
                    //cout<< "holding cost: "<< h[i] * (N[i] - M[i])* 1/r * (-exp(-r*T)+exp(-r*last_T)) <<endl;
                    cumHoldingCost += h[i] * (N[i] - M[i])* 1/r * (-exp(-r*T)+exp(-r*last_T)); 
                    if (T>T_0){
                        ndCumHoldingCost += h[i] * (N[i] - M[i]) * deltaT;
                    }
                }
    
                N[customerType]++;
                if (showstep){
                    printQueueLengths(N, M, I);
                }
                clockTick(customerType, generator, renegeTimeList);
    
            } else if (nextEventIndex < I) {  // Next event is an arrival
                CUSTOMER customer = q[nextEventIndex].first;
                int customerType = customer.getType();
                Queues[customerType].joinQueue(customer);
                if (showstep){
                    cout << "class " << nextEventIndex << " Arrval at time "<< q[nextEventIndex].first.getArrival() <<endl;
                }
                // when the arrival happens, add record of arrival and regene time to the TimeList
                arrivalTimeList[customerType].push_back(q[nextEventIndex].first.getArrival());
                renegeTimeList[customerType].push_back(q[nextEventIndex].first.getRenege());
                // after adding new reneging time, decide which one is the next possible leaving customer
                renegeClockTick(customerType, generator, renegeTimeList); 
        
                eventComplete(nextEventIndex);
                //cout << "Current time: " << T << endl;
    
                double deltaT = T - last_T;
                for (int i = 0; i < I; ++i) {
                     //cout<< "holding cost: "<< h[i] * (N[i] - M[i])* 1/r * (-exp(-r*T)+exp(-r*last_T)) <<endl;
                    cumHoldingCost += h[i] * (N[i] - M[i]) * 1/r * (-exp(-r*T)+exp(-r*last_T));
                    if (T>T_0){
                        ndCumHoldingCost += h[i] * (N[i] - M[i]) * deltaT;
                    }
                }
    
                N[customerType]++;
                if (showstep){
                    printQueueLengths(N, M, I);
                }
    
                if (policy != "continuousPolicy"){
                    // Check for available matches
                    vector<int> availableIndices;  // Change to vector to preserve order
                    for (int i = 0; i < matchMap[customerType].size(); ++i) {
                        if (Queues[matchMap[customerType][i]].getSize() > 0 & matchValue[customerType][i] >= 0) {
                            availableIndices.push_back(i);  // Insert into vector
                        }
                    }
    
                    if (availableIndices.empty()) {
                        if (showstep){
                            cout << "No available matching" << endl;
                            printQueueLengths(N, M, I);}
                        clockTick(customerType, generator, renegeTimeList); 
                        
                        continue;
                    }

                    // Match with policy
                    CUSTOMER matchResult;
                    if (policy == "greedy") {
                        matchResult = greedyMatchingRoute(customer, availableIndices);
                    } else if (policy == "greedyBasic") {
                        vector<int> availableIndicesBasic;
    
                        // Loop through matchMapBasic[customerType] and collect valid indices having jobs waiting
                        for (int i = 0; i < matchMapBasic[customerType].size(); ++i) {
                            if (Queues[matchMapBasic[customerType][i]].getSize() > 0) {
                                //cout << "class: " << customerType +1 <<", possile match:" << matchMapBasic[customerType][i] +1<< endl;
                                availableIndicesBasic.push_back(i);  // Collect valid indices
                            }
                        }
                        // Check if availableIndicesBasic is empty
                        if (availableIndicesBasic.empty()) {
                            //cout << "No available BASIC matching" << endl;
                            //printQueueLengths(N, M, I);
                            clockTick(customerType, generator, renegeTimeList);  
                            continue;  // Skip to the next iteration
                        }
                        matchResult = greedyBasicMatchingRoute(customer, availableIndicesBasic);  // New policy function
                    } else if (policy == "FCFS"){
                        matchResult = FCFSMatchingRoute(customer, availableIndices, arrivalTimeList);
                        // for (int i = 0; i < I; ++i) {
                        //     queueList[i] = Queues[i].getSize(); 
                        //     }
                    } else if (policy == "LQFS"){
                        matchResult = LQFSMatchingRoute(customer, availableIndices);
                        // for (int i = 0; i < I; ++i) {
                        //     queueList[i] = Queues[i].getSize(); 
                        //     }
                    } 
    
                    CUSTOMER matchCustomer = matchResult;
    
                    int matchCustomerType = matchCustomer.getType();
    
                    // if our policy indicates not to match, then skip to the next iteration
                    if (matchCustomerType == -1){
                        if (showstep){
                        cout << "Our policy doesn't allow matching" << endl;
                        }
                        clockTick(customerType, generator, renegeTimeList);  
                        continue;
                    }

                    // Pop the first reneging time from both customer queues
                    renegeTimeList[customerType].erase(renegeTimeList[customerType].begin());
                    renegeTimeList[matchCustomerType].erase(renegeTimeList[matchCustomerType].begin());
    
                    // after matching customers delete their reneging time, decide which one is the next possible reneging customer
                    renegeClockTick(customerType, generator, renegeTimeList); 
                    renegeClockTick(matchCustomerType, generator, renegeTimeList); 
    
                    Queues[customerType].commitQueue();
                    Queues[matchCustomerType].commitQueue();
    
                    M[customerType]++;
                    M[matchCustomerType]++;
                    if (showstep){
                    cout << "Matching class " << customerType + 1 << " and " << matchCustomerType + 1 << endl;
                    printQueueLengths(N, M, I);
                    }
                    clockTick(customerType, generator, renegeTimeList);
                } 
                else if (policy == "continuousPolicy" && !dynamic){
                        double rawGuided;
                        vector<double> uFun;
                        bool revisit = false;
                        for (int i = 0; i < I; ++i) { 
                            queueList[i] = Queues[i].getSize();    
                        }
    
                        uFun = nnModelOutput(queueList, gradMap, predictor);
    
                        // Create a vector of indices
                        vector<int> indices(uFun.size());
                        for (size_t i = 0; i < indices.size(); ++i) {
                            indices[i] = i; // Initialize with 0, 1, 2, ...
                        }
    
                        // Sort indices based on the values in the original vector
                        sort(indices.begin(), indices.end(), [&uFun](int i1, int i2) {
                            return uFun[i1] > uFun[i2]; // Descending order
                        });
    
                    // // Create a uFunOrdered vector using the sorted indices
                    // uFunOrdered.clear();
                    // uFunOrdered.resize(J, 0);
                    // for (size_t i = 0; i < indices.size(); ++i) {
                    //     uFunOrdered[i] = uFun[indices[i]];
                    // }
    
    
                        for (int idx: indices){
    
                            int numMatch = 0;   //actual match
                            int numGuided = 0;  //policy guided match
                            int leftClass = joinClass[idx][0];
                            int rightClass = joinClass[idx][1];
                            int leftQueue = Queues[leftClass].getSize();
                            int rightQueue = Queues[rightClass].getSize();
                            bool negIndicator = false;
    
                            if (deltaT <0){
                                cout << "arrival error" << endl;
                            }
                            if (uFun[idx] >= 0){
    
                                rawGuided = deltaT *n* (x[idx] + b / sqrt(n));
                                if (showstep){
                                cout << "U positive" << endl;
                                cout<<"rawGuided"<< rawGuided << endl;
                                }
                                if (rawGuided < epsilon){
                                    numGuided = 0;
                                } else {
                                numGuided = static_cast<int>(ceil(rawGuided-epsilon)); //guided by policy 
                                }               
                                numMatch = min(min(leftQueue, rightQueue), numGuided);
    
                            } else if (x[idx]>0) {
    
                                negIndicator = true;
                                rawGuided = deltaT * n* (x[idx] - b / sqrt(n));
                                if (showstep){
                                cout << "U negative but basic" << endl;
                                cout<<"rawGuided"<< rawGuided << endl;
                                }
                                if (rawGuided < epsilon){
                                    numGuided = 0;
                                } else {
                                    numGuided = max(0, static_cast<int>(ceil(rawGuided-epsilon))); //guided by policy 
                                }                                
                                //cout << "numGuided: " << numGuided <<endl;
                                numMatch = min(min(leftQueue, rightQueue), numGuided);       
    
                            } else {
                                negIndicator = true;
                                numMatch = 0;
                                //cout << "U negative but nonbasic" << endl;
                            }
    
                            // if our policy indicates not to match, then skip to the next iteration
                            if (numMatch == 0){
                                if (showstep){
                                //cout << "No AVAILABLE activity" << idx << "matches" << endl;
                                }
                                continue;
                            }
                            if (revisit){
                                static_count += 1;
                            }
                            revisit = true;
    
                            for (int num = 0; num < numMatch; ++num){
                                if (showstep){
                                    cout << "Matching class " << leftClass + 1 << " and " << rightClass + 1 << endl;
                                }
                                cumMatchValue += matchValueMap[leftClass][rightClass]* exp(-T* r);
                                if (T>T_0){
                                    ndCumMatchValue += matchValueMap[leftClass][rightClass];
                                }
                                N_neo[leftClass][rightClass - L]++;  // Safe access to N_neo
                                if (negIndicator){
                                N_neo_neg[leftClass][rightClass - L]++;
                                }
                                // Pop the first reneging time from both customer queues
                                renegeTimeList[leftClass].erase(renegeTimeList[leftClass].begin());
                                renegeTimeList[rightClass].erase(renegeTimeList[rightClass].begin());
    
                                // after matching customers delete their reneging time, decide which one is the next possible reneging customer
                                renegeClockTick(leftClass, generator, renegeTimeList); 
                                renegeClockTick(rightClass, generator, renegeTimeList); 
                                Queues[leftClass].commitQueue();
                                Queues[rightClass].commitQueue();
    
                                M[leftClass]++;
                                M[rightClass]++;
                                }
                                  
                            } 
                        if (showstep){
                            printQueueLengths(N, M, I);
                        } 
                        clockTick(customerType, generator, renegeTimeList);             
                        }    
                else if (policy == "continuousPolicy" && dynamic) {          //continuous and dynamic
                    double rawGuided;
                    vector<double> uFun;
                    bool revisit = false;
                    // Initialize queue sizes and compute initial uFun
                    for (int i = 0; i < I; ++i) { 
                        queueList[i] = Queues[i].getSize();    
                    }
                    uFun = nnModelOutput(queueList, gradMap, predictor);
    
                    while (true) {
                        // Create a vector of indices and sort based on the updated uFun
                        vector<int> indices(uFun.size());
                        for (size_t i = 0; i < indices.size(); ++i) {
                            indices[i] = i; // Initialize with 0, 1, 2, ...
                        }
                        sort(indices.begin(), indices.end(), [&uFun](int i1, int i2) {
                            return uFun[i1] > uFun[i2]; // Descending order
                        });
    
                        bool matchPerformed = false; // Track if any match is performed
    
                        // Iterate through the sorted indices
                        for (int idx : indices) {
                            int numMatch = 0;   // Actual number of matches
                            int numGuided = 0;  // Policy-guided number of matches
                            int leftClass = joinClass[idx][0];
                            int rightClass = joinClass[idx][1];
                            int leftQueue = Queues[leftClass].getSize();
                            int rightQueue = Queues[rightClass].getSize();
                            bool negIndicator = false;
                            if (deltaT <0){
                                cout << "arrival error" << endl;
                            }
                            if (showstep){
                            cout << "WHICH ACTIVITY: " << idx << endl;
                            }
                            // Determine the number of matches based on uFun[idx]
                            if (uFun[idx] >= 0){
                                rawGuided = deltaT * n* (x[idx] + b / sqrt(n));
                                if (showstep){
                                cout << "U positive" << endl;
                                cout<<"rawGuided"<< rawGuided<< endl;
                                }
                                if (rawGuided < epsilon){
                                    numGuided = 0;
                                } else {
                                numGuided = static_cast<int>(ceil(rawGuided-epsilon)); //guided by policy 
                                }                                
                                numMatch = min(min(leftQueue, rightQueue), numGuided);
                            } else if (x[idx]>0) {
                                rawGuided = deltaT * n* (x[idx] - b/ sqrt(n));
                                negIndicator = true;
                                if (showstep){
                                cout << "U negative but basic" << endl;
                                cout<<"rawGuided"<< rawGuided<< endl;
                                }
                                if ( rawGuided < epsilon){
                                    numGuided = 0;
                                } else {
                                numGuided = max(0, static_cast<int>(ceil(rawGuided-epsilon))); //guided by policy 
                                }
                                //cout << "numGuided: " << numGuided <<endl;
                                numMatch = min(min(leftQueue, rightQueue), numGuided);   
                            } else {
                                negIndicator = true;
                                numMatch = 0;
                                if (showstep){
                                    cout << "U negative but nonbasic" << endl;
                                }
                            }
    
                            // Skip if no matches are possible
                            if (numMatch == 0) {
                                continue;
                            }
    
                            // Perform only one match and break immediately after
                            cumMatchValue += matchValueMap[leftClass][rightClass]* exp(-T* r);
                            if (T>T_0){
                                ndCumMatchValue += matchValueMap[leftClass][rightClass];
                            }
                            N_neo[leftClass][rightClass - L]++;
                            if (negIndicator){
                                N_neo_neg[leftClass][rightClass - L]++;
                            }
    
                            if (showstep){
                                cout<< "MATCH CLASS "<< leftClass << " and " << rightClass << endl;
                            }
    
                            // Remove the first reneging time from both customer queues
                            renegeTimeList[leftClass].erase(renegeTimeList[leftClass].begin());
                            renegeTimeList[rightClass].erase(renegeTimeList[rightClass].begin());
    
                            // After matching customers, update the reneging clock
                            renegeClockTick(leftClass, generator, renegeTimeList);
                            renegeClockTick(rightClass, generator, renegeTimeList);
    
                            // Commit the changes in queues
                            Queues[leftClass].commitQueue();
                            Queues[rightClass].commitQueue();
    
                            // Update match counts
                            M[leftClass]++;
                            M[rightClass]++;
    
                            // Indicate a match was performed and break to recompute uFun
                            matchPerformed = true;
                            break; // Break immediately after the first match for this idx
                        }
    
                        // If no match was performed, exit the while loop
                        if (!matchPerformed) {
                            break;
                        }
                        if (revisit){
                            dynamic_count += 1;
                        }
                        revisit = true; 
                        // Update queue sizes and recompute uFun
                        for (int i = 0; i < I; ++i) {
                            queueList[i] = Queues[i].getSize();
                        }
                        uFun = nnModelOutput(queueList, gradMap, predictor);
                    }
                        if (showstep){
                            printQueueLengths(N, M, I);
                        } 
                    clockTick(customerType, generator, renegeTimeList);     
                } else {
                    cout << "ERROR: Specify a valid policy" << endl;
                }
                    
    
            }else { // Next event is an renege
                //cout << "Next event index: " << nextEventIndex << endl;       
                int customerType = nextEventIndex - I;
                eventComplete(nextEventIndex);    
                double deltaT = T - last_T;
    
                if (deltaT <0){
                    cout << "reneging error" << endl;
                }
                for (int i = 0; i < I; ++i) {
                    //cout<< "holding cost: "<< h[i] * (N[i] - M[i])* 1/r * (-exp(-r*T)+exp(-r*last_T)) <<endl;
                    cumHoldingCost += h[i] * (N[i] - M[i]) * 1/r * (-exp(-r*T)+exp(-r*last_T)) ;
                    if (T>T_0){
                        ndCumHoldingCost += h[i] * (N[i] - M[i]) * deltaT;
                    }
                }
                // Pop the earliest reneging time from customer queues
                auto min_it = std::min_element(renegeTimeList[customerType].begin(), renegeTimeList[customerType].end());
    
                // Compute the index of the minimum element
                int min_index = std::distance(renegeTimeList[customerType].begin(), min_it);
    
                // Erase the element at min_index in both renegeTimeList and arrivalTimeList
                renegeTimeList[customerType].erase(renegeTimeList[customerType].begin() + min_index);
                arrivalTimeList[customerType].erase(arrivalTimeList[customerType].begin() + min_index);
    
                renegeClockTick(customerType, generator, renegeTimeList);

                cumRenegeCost += renegeCost[customerType] * exp(-T* r);
                if (T>T_0){
                    ndCumRenegeCost += renegeCost[customerType]; 
                }
    
                if (deltaT <0){
                printQueueLengths(N, M, I);
                }
                Queues[customerType].commitQueue();
                M[customerType]++;
                if (deltaT <0){
                cout << "Class " << customerType + 1 << " reneges **************************"<< endl;
                printQueueLengths(N, M, I);
                }
    
                if (policy == "continuousPolicy" && !dynamic){
                    /////////////////// dynamic branch check ////////////////////////////////////// 
                    double rawGuided;
                    vector<double> uFun;
                    for (int i = 0; i < I; ++i) { 
                        queueList[i] = Queues[i].getSize();    
                    }
    
                    uFun = nnModelOutput(queueList, gradMap, predictor);
                    bool revisit = false;
                    // Create a vector of indices
                    vector<int> indices(uFun.size());
                    for (size_t i = 0; i < indices.size(); ++i) {
                        indices[i] = i; // Initialize with 0, 1, 2, ...
                    }
    
                    // Sort indices based on the values in the original vector
                    sort(indices.begin(), indices.end(), [&uFun](int i1, int i2) {
                        return uFun[i1] > uFun[i2]; // Descending order
                    });
    
                    // Create a uFunOrdered vector using the sorted indices
                    uFunOrdered.clear();
                    uFunOrdered.resize(J, 0);
                    for (size_t i = 0; i < indices.size(); ++i) {
                        uFunOrdered[i] = uFun[indices[i]];
                    }
    
    
                    for (int idx: indices){
    
                        int numMatch = 0;   //actual match
                        int numGuided = 0;  //policy guided match
                        int leftClass = joinClass[idx][0];
                        int rightClass = joinClass[idx][1];
                        int leftQueue = Queues[leftClass].getSize();
                        int rightQueue = Queues[rightClass].getSize();
                        bool negIndicator = false;
    
                        if (uFun[idx] >= 0){
                                rawGuided = deltaT *n* (x[idx] + b / sqrt(n));
                                if (showstep){
                                cout << "U positive" << endl;
                                cout<<"rawGuided"<< rawGuided << endl;
                                }
                                if (rawGuided < epsilon){
                                    numGuided = 0;
                                } else {
                                numGuided = static_cast<int>(ceil(rawGuided-epsilon)); //guided by policy 
                                }                          
                                numMatch = min(min(leftQueue, rightQueue), numGuided);
    
                        } else if (x[idx]>0) {
    
                                negIndicator = true;
                                rawGuided = deltaT * n* (x[idx] - b / sqrt(n));
                                if (showstep){
                                cout << "U negative but basic" << endl;
                                cout<<"rawGuided"<< rawGuided << endl;
                                }
                                if (rawGuided < epsilon){
                                    numGuided = 0;
                                } else {
                                    numGuided = max(0, static_cast<int>(ceil(rawGuided-epsilon))); //guided by policy 
                                }
                                //cout << "numGuided: " << numGuided <<endl;
                                numMatch = min(min(leftQueue, rightQueue), numGuided);       
                              
                        } else {
                            negIndicator = true;
                            numMatch = 0;
                            }
    
                        // if our policy indicates not to match, then skip to the next iteration
                        if (numMatch == 0){
                            if (showstep){
                            //cout << "No AVAILABLE activity" << idx << "matches" << endl;
                            }
                            continue;
                        } else {
                             //cout << "reneging helps! "<< endl;
                            // printQueueLengths(N, M, I);
                        }
    
                        if (revisit){
                            static_count += 1;
                        }
                        revisit = true;
    
                        for (int num = 0; num < numMatch; ++num){
                            if (showstep){
                                cout << "Matching class " << leftClass + 1 << " and " << rightClass + 1 << endl;
                            }
                            cumMatchValue += matchValueMap[leftClass][rightClass]* exp(-T* r);
                            if (T>T_0){
                                ndCumMatchValue += matchValueMap[leftClass][rightClass];
                            }
                            N_neo[leftClass][rightClass - L]++;  // Safe access to N_neo
                            if (negIndicator){
                                N_neo_neg[leftClass][rightClass - L]++;
                            }
                            // Pop the first reneging time from both customer queues
                            renegeTimeList[leftClass].erase(renegeTimeList[leftClass].begin());
                            renegeTimeList[rightClass].erase(renegeTimeList[rightClass].begin());
    
                            // after matching customers delete their reneging time, decide which one is the next possible reneging customer
                            renegeClockTick(leftClass, generator, renegeTimeList); 
                            renegeClockTick(rightClass, generator, renegeTimeList); 
                            Queues[leftClass].commitQueue();
                            Queues[rightClass].commitQueue();
    
                            M[leftClass]++;
                            M[rightClass]++;
                            }
    
                                
                        } 
                    if (showstep){
                        printQueueLengths(N, M, I);
                    } 
                } else if (policy == "continuousPolicy" && dynamic){
                    vector<double> uFun;
                    double rawGuided;
                    bool revisit = false;
                    // Initialize queue sizes and compute initial uFun
                    for (int i = 0; i < I; ++i) { 
                        queueList[i] = Queues[i].getSize();    
                    }
                    uFun = nnModelOutput(queueList, gradMap, predictor);
    
                    while (true) {
                        // Create a vector of indices and sort based on the updated uFun
                        vector<int> indices(uFun.size());
                        for (size_t i = 0; i < indices.size(); ++i) {
                            indices[i] = i; // Initialize with 0, 1, 2, ...
                        }
                        sort(indices.begin(), indices.end(), [&uFun](int i1, int i2) {
                            return uFun[i1] > uFun[i2]; // Descending order
                        });
    
                        bool matchPerformed = false; // Track if any match is performed
    
                        // Iterate through the sorted indices
                        for (int idx : indices) {
                            int numMatch = 0;   // Actual number of matches
                            int numGuided = 0;  // Policy-guided number of matches
                            int leftClass = joinClass[idx][0];
                            int rightClass = joinClass[idx][1];
                            int leftQueue = Queues[leftClass].getSize();
                            int rightQueue = Queues[rightClass].getSize();
                            bool negIndicator = false;
                            if (showstep){
                            cout << "WHICH ACTIVITY: " << idx << endl;
                            }
                            // Determine the number of matches based on uFun[idx]
                            if (uFun[idx] >= 0) {
                                rawGuided = deltaT * n * (x[idx] + b / sqrt(n));
                                if (showstep){
                                cout << "deltaT " << deltaT << endl; 
                                cout<<"rawGuided"<<rawGuided  << endl;
                                }
                                if (rawGuided < epsilon){
                                    numGuided = 0;
                                } else {
                                numGuided =  static_cast<int>(ceil(rawGuided-epsilon));
                                } 
                                numMatch = min({leftQueue, rightQueue, numGuided});
                            } else if (x[idx] > 0) {
                                negIndicator = true;
                                rawGuided = deltaT *n* (x[idx] - b / sqrt(n));
                                if (showstep){
                                cout<<"deltaT *n* (x[idx] - b / sqrt(n))"<< rawGuided<< endl;
                                }
                                if (rawGuided < epsilon){
                                    numGuided = 0;
                                } else {
                                numGuided = max(0, static_cast<int>(ceil(rawGuided-epsilon)));
                                }  
                                numMatch = min({leftQueue, rightQueue, numGuided});
                            } else {
                                negIndicator = true;
                                numMatch = 0;
                            }
    
                            // Skip if no matches are possible
                            if (numMatch == 0) {
                                continue;
                            } else {
                            if (showstep){
                            cout << "reneging helps! "<< endl;
                            printQueueLengths(N, M, I);
                            }
    
                            }
    
                            // Perform only one match and break immediately after
                            cumMatchValue += matchValueMap[leftClass][rightClass]* exp(-T* r);
                            if (T>T_0){
                                ndCumMatchValue += matchValueMap[leftClass][rightClass];
                            }
                            N_neo[leftClass][rightClass - L]++;
                            if (negIndicator){
                                N_neo_neg[leftClass][rightClass - L]++;
                            }
    
                            if (showstep){
                                cout<< "MATCH CLASS "<< leftClass << " and " << rightClass << endl;
                            }
                            // Remove the first reneging time from both customer queues
                            renegeTimeList[leftClass].erase(renegeTimeList[leftClass].begin());
                            renegeTimeList[rightClass].erase(renegeTimeList[rightClass].begin());
    
                            // After matching customers, update the reneging clock
                            renegeClockTick(leftClass, generator, renegeTimeList);
                            renegeClockTick(rightClass, generator, renegeTimeList);
                            
                            // Commit the changes in queues
                            Queues[leftClass].commitQueue();
                            Queues[rightClass].commitQueue();
    
                            // Update match counts
                            M[leftClass]++;
                            M[rightClass]++;
    
                            // Indicate a match was performed and break to recompute uFun
                            matchPerformed = true;
                            break; // Break immediately after the first match for this idx
                        }
    
                        // If no match was performed, exit the while loop
                        if (!matchPerformed) {
                            break;
                        }
    
                        if (revisit){
                            dynamic_count += 1;
                        }
                        revisit = true; 
                        // Update queue sizes and recompute uFun
                        for (int i = 0; i < I; ++i) {
                            queueList[i] = Queues[i].getSize();
                        }
                        uFun = nnModelOutput(queueList, gradMap, predictor);
                    }
                        if (showstep){
                            printQueueLengths(N, M, I);
                        } 
                }
            }
                
            // for (int j = 0; j < I; ++j){
            //     cout << "arrivalTimeList for class"<< j << " now: [";
    
            //     for (int i = 0; i < arrivalTimeList[j].size(); ++i){
            //         cout << arrivalTimeList[j][i] << ", ";
            //     }
            //     cout << "]" << endl;
            //     cout << "renegeTimeList for class"<< j << " now: [";
            //     for (int i = 0; i < renegeTimeList[j].size(); ++i){
            //         cout << renegeTimeList[j][i] << ", ";
            //     }
            //     cout << "]" << endl;
            //     }
        }
        // std::cout << "queueList: ";
        // for (int num : queueList) {
        //     std::cout << num << " ";
        // }
        // std::cout << std::endl;
        // printQueueLengths(N, M, I);

        // std::ofstream out("queue_length_over_time_24_LCFC.txt");
        // for (size_t i = 0; i < time_log.size(); ++i) {
        //     out << time_log[i] << " " << queue_log[i] << "\n";
        // }
        // out.close();
        return make_tuple(cumHoldingCost, cumMatchValue, cumRenegeCost, ndCumHoldingCost, ndCumMatchValue, ndCumRenegeCost);
    }
    
    // Function to compute the mean of a vector
    double compute_mean(const vector<double>& data) {
        return accumulate(data.begin(), data.end(), 0.0) / data.size();
    }
    
    // Function to compute the standard deviation of a vector
    double compute_standard_deviation(const vector<double>& data, double mean) {
        double sum_of_squares = 0.0;
        for (double value : data) {
            sum_of_squares += (value - mean) * (value - mean);
        }
        return sqrt(sum_of_squares / data.size());
    }
    
    // Function to compute confidence intervals
    pair<double, double> compute_confidence_interval(const vector<double>& data, double confidence_level = 0.95) {
        double mean = compute_mean(data);
        double std_dev = compute_standard_deviation(data, mean);
        double z_value = 1.96;  // z-value for 95% confidence interval
        double margin_of_error = z_value * (std_dev / sqrt(data.size()));
        
        return make_pair(mean - margin_of_error, mean + margin_of_error);
    } 
    void printMatchMap(const vector<vector<int>>& matchMap, const string& name) {
        cout << name << ":\n";
        for (size_t i = 0; i < matchMap.size(); ++i) {
            cout << "Row " << i+1 << ": ";
            for (size_t j = 0; j < matchMap[i].size(); ++j) {
                cout << matchMap[i][j] + 1 << " ";
            }
            cout << endl;
        }
        cout << "-----------------------------------\n";
    }

    void printMatchValue(const vector<vector<double>>& matchValue, const string& name) {
        cout << name << ":\n";
        for (size_t i = 0; i < matchValue.size(); ++i) {
            cout << "Row " << i+1 << ": ";
            for (size_t j = 0; j < matchValue[i].size(); ++j) {
                cout << matchValue[i][j] << " ";
            }
            cout << endl;
        }
        cout << "-----------------------------------\n";
    }

    void printVector(const vector<double>& vecValue, const string& name) {
        cout << name << ":\n";
        for (size_t i = 0; i < vecValue.size(); ++i) {
            cout << vecValue[i] << " ";
        }
        cout << "-----------------------------------\n";
    }
    // Main function
    int main() {
        // Create and seed the random number generator once
        random_device rd;
        vector<vector<double>> unorderedMatchValue;
        vector<vector<double>> unorderedMatchValueBasic;
        //vector<vector<int>> joinClass;
    
        // Vector to store the results from each simulation
        vector<double> holding_costs(num_simulations);
        vector<double> matching_values(num_simulations);
        vector<double> reneging_costs(num_simulations);
        vector<double> nd_holding_costs(num_simulations);
        vector<double> nd_matching_values(num_simulations);
        vector<double> nd_reneging_costs(num_simulations);
        vector<double> total_values(num_simulations);
        vector<double> nd_total_values(num_simulations);
        vector<double> final_values_centered(num_simulations);
    
        cout <<" Policy: " << policy << endl;
        for (double& rate : arrivalRates) {
            rate *= n * rho;  // Multiply each element by n and rho
        }
    
        I = arrivalRates.size();
        aveMatchCount.resize(L, vector<double>(I - L, 0)); 
        aveMatchCountNeg.resize(L, vector<double>(I - L, 0)); 
        J = v.size();
    
        for (int j=0; j<J; ++j){
            spp_value += v[j] * x[j];
        }
        spp_value = spp_value * sqrt(n)/r;

        // Fill in matchMap based on R matrix
        for (int i = 0; i < I; ++i) {
            vector<int> columns_with_ones;
            vector<double> columns_with_values;
            vector<double> columns_with_values_basic;
    
            // Get the column indices where the value is 1 in the current row of R
            for (int j = 0; j < R[i].size(); ++j) {
                if (R[i][j] == 1) {
                    columns_with_ones.push_back(j);
                    columns_with_values.push_back(v[j]);  
                    if (j < num_basic){
                    columns_with_values_basic.push_back(v[j]);     
                    }              
                }
            }
    
            unorderedMatchValue.push_back(vector<double>(columns_with_values.begin(), columns_with_values.end()));
            unorderedMatchValueBasic.push_back(vector<double>(columns_with_values_basic.begin(), columns_with_values_basic.end()));
    
            // For each column found in the row, find the row indices where the value is 1 in R
            set<int> rows_with_ones;
            vector<int> rows_with_ones_ordered;
            set<int> rows_with_ones_basic;
            for (int col : columns_with_ones) {
                for (int row = 0; row < R.size(); ++row) {
                    if (R[row][col] == 1) {
                        rows_with_ones.insert(row);
                        rows_with_ones_ordered.push_back(row);
                        if (x[col] != 0) {
                        rows_with_ones_basic.insert(row);
                        }
                    }
                }
            }
    
            // Get unique row indices (excluding the current row)
            rows_with_ones.erase(i);
            rows_with_ones_basic.erase(i);
            rows_with_ones_ordered.erase(
                std::remove(rows_with_ones_ordered.begin(), rows_with_ones_ordered.end(), i),
                rows_with_ones_ordered.end()
            );
    
            // Convert set to vector and append to matchMap
            matchMap.push_back(vector<int>(rows_with_ones.begin(), rows_with_ones.end()));
            matchMapBasic.push_back(vector<int>(rows_with_ones_basic.begin(), rows_with_ones_basic.end()));
            matchOrder.push_back(vector<int>(rows_with_ones_ordered.begin(), rows_with_ones_ordered.end()));
            for (int i = 0; i < matchOrder.size(); ++i) {
                for (int j = 0; j < matchOrder[i].size(); ++j){
                    if (matchOrder[i][j] > L-1) {
                        matchOrder[i][j] -= L;
                    }
            }
        }
        }
    
        // correct on mar 27 2025
        // Combined Logic to Process Both
        for (int i = 0; i < unorderedMatchValue.size(); ++i) {
            // Initialize rows with zeros for reordering
            vector<double> reorderedRow(matchOrder[i].size(), 0);
    
            // Create an absolute order mapping for matchOrder[i]
            vector<int> sortedIndices = matchOrder[i];  
            sort(sortedIndices.begin(), sortedIndices.end());  // Sort to get absolute order
            
            unordered_map<int, int> indexMapping;
            for (int j = 0; j < sortedIndices.size(); ++j) {
                indexMapping[sortedIndices[j]] = j;  // Map row index to absolute order position
            }
    
            // Process unorderedMatchValue using absolute order
            for (int j = 0; j < unorderedMatchValue[i].size(); ++j) {
                int absoluteIndex = indexMapping[matchOrder[i][j]];  // Get correct position
                reorderedRow[absoluteIndex] = unorderedMatchValue[i][j];
            }
    
            // Store results
            matchValue.push_back(reorderedRow);
        }  
    
        // Iterate through the matrix column by column
        for (size_t col = 0; col < R[0].size(); ++col) {
            // Ensure there's space for the current column in joinClass
            if (col >= joinClass.size()) {
                joinClass.push_back(vector<int>()); // Add a new empty vector for this column
            }
    
            for (size_t row = 0; row < R.size(); ++row) {
                if (R[row][col] == 1) {
                    joinClass[col].push_back(row); // Safely push back row index
                }
            }
        }

        for (size_t i = 0; i < matchMap.size(); ++i) {
            std::unordered_map<int, double> rowMap;
            for (size_t j = 0; j < matchMap[i].size(); ++j) {
                rowMap[matchMap[i][j]] = matchValue[i][j];
            }
            matchValueMap.push_back(std::move(rowMap));
        }

        // for (size_t i = 0; i < matchValueMap.size(); ++i) {
        //     std::cout << "Row " << i << ":\n";
        //     for (const auto& [classID, val] : matchValueMap[i]) {
        //         std::cout << "  matchValue[" << i << "][" << classID << "] = " << val << "\n";
        //     }
        // }
        // // Print matchMap and matchMapBasic
        // printMatchMap(matchMap, "matchMap");
        // printMatchMap(matchMapBasic, "matchMapBasic");       
        // printMatchValue(unorderedMatchValue, "unorderedMatchValue");
        // printMatchValue(matchValue, "matchValue");
        // printMatchMap(joinClass, "joinClass");
        // Print the joinClass vector
        // std::cout << "matchOrder:" << std::endl;
        // for (size_t col = 0; col < matchOrder.size(); ++col) {
        //     std::cout << "Column " << col << ": ";
        //     for (int row : matchOrder[col]) {
        //         std::cout << row << " ";
        //     }
        //     std::cout << std::endl;
        // }
    
    
        for (int sim = 0; sim < num_simulations; ++sim) {
    
            mt19937 generator(2025 + sim);  // Seed the generator differently for each simulation
            
            // Reset time-related variables for each simulation
            T = 0;
            last_T = 0;
            cumHoldingCost = 0;
            cumMatchValue = 0;
            cumRenegeCost = 0;
            ndCumHoldingCost = 0;
            ndCumMatchValue = 0;
            ndCumRenegeCost = 0;
            
            renegeTimeList.clear(); 
            // Clear and reset vectors
            N.clear();   // Reset the vector for customers generated
            M.clear();   // Reset the vector for customers exited
            D.clear();   // Reset the vector for average system time
            N_neo.clear();  // Clear the matching record
            N_neo_neg.clear();  // Clear the matching record
            q.clear();
            Queues.clear();
            Customers.clear();
            // Continue with simulation-specific variables
            //srand(time(0) + sim);  // Use `sim` to generate different seeds for each simulation
            cout << "Simulation " << sim + 1 << endl;
    
            // Initialization
            I = arrivalRates.size();
            N.resize(I, 0);  // Reinitialize to zero based on the size `I`
            M.resize(I, 0);  // Reinitialize to zero based on the size `I`
            D.resize(I, 0);  // Reinitialize to zero based on the size `I`
            N_neo.resize(L, vector<int>(I - L, 0));  // Reinitialize based on `L` and `I`
            N_neo_neg.resize(L, vector<int>(I - L, 0));  // Reinitialize based on `L` and `I`
            q.resize(I + I, make_pair(CUSTOMER(-1), -1));
            renegeTimeList.resize(I); 
            // Initialize customers and queues
            Queues.resize(I);         // Reset the size of Queues
            Customers.resize(I);      // Reset the size of Customers
            for (int i = 0; i < I; ++i) {
                Customers[i] = CUSTOMER(i);  // Pass category to constructor
            }
    
            // Simulate
            tuple<double, double, double, double, double, double> result = simulate(Horizon_t, policy, generator);
            double holding_cost = get<0>(result);
            double matching_value = get<1>(result);
            double reneging_cost = get<2>(result);       
            double nd_holding_cost = get<3>(result);
            double nd_matching_value = get<4>(result);
            double nd_reneging_cost = get<5>(result);    
    
            // Store results for later processing
            // holding_cost = static_cast<double>(holding_cost/n);
            // reneging_cost =  static_cast<double>(reneging_cost/n);

            holding_costs[sim] = holding_cost;
            matching_values[sim] = matching_value;
            reneging_costs[sim] = reneging_cost;
            total_values[sim] = matching_value - holding_cost - reneging_cost;

            nd_holding_costs[sim] = nd_holding_cost;
            nd_matching_values[sim] = nd_matching_value;
            nd_reneging_costs[sim] = nd_reneging_cost;
            nd_total_values[sim] = nd_matching_value - nd_holding_cost - nd_reneging_cost;

            final_values_centered[sim] = spp_value - total_values[sim] / sqrt(n) - nd_total_values[sim] * exp(r*(- Horizon_t))/(r*sqrt(n)*(Horizon_t-T_0));
            

            // cout << "------------------------------------------"<< endl;
            // // Print results of the current simulation
            // cout << "Matching value: " << matching_value << endl;        
            // cout << "Holding cost: " << holding_cost << endl;
            // cout << "Reneging cost: " << reneging_cost << endl;
            // cout << "Total value: " << total_values[sim] / sqrt(n) << endl;
            // if (total_values[sim]<0){
            //     cout << "Total value: " << total_values[sim] << endl;   
            // }
            // // cout << "Non-discounted Matching value: " << nd_matching_value << endl;        
            // // cout << "Non-discounted Holding cost: " << nd_holding_cost << endl;
            // // cout << "Non-discounted Reneging cost: " << nd_reneging_cost << endl;
            // cout << "Non-discounted Total value: " << nd_total_values[sim] * exp(r*(- Horizon_t))/(r*sqrt(n)*(Horizon_t-T_0)) << endl;
            // // if (nd_total_values[sim]<0){
            // //     cout << "Non-discounted Total value: " << nd_total_values[sim] * exp(r*(T_0 - Horizon_t))/(r*sqrt(n)*(Horizon_t-T_0))<< endl;   
            // // }
            
    
        for (int i = 0; i < N_neo.size(); ++i) {
            for (int j = 0; j < N_neo[i].size(); ++j){
                aveMatchCountNeg[i][j] +=  static_cast<double>(N_neo_neg[i][j])/num_simulations;
                aveMatchCount[i][j] +=  static_cast<double>(N_neo[i][j])/num_simulations;
            }
        }
        }
        cout << "------------------------------------------"<< endl;
        cout << "scaled_spp_value"<< spp_value << endl;
        cout <<" Policy: " << policy << endl;
        if (dynamic){
            cout << "Dynamic"<< endl;
        } 
        cout << fixed << setprecision(2);
       // Calculate and display the average and confidence interval for final values
        double mean_final_value_centered = compute_mean(final_values_centered);
        pair<double, double> final_value_centered_ci = compute_confidence_interval(final_values_centered);
    
        cout << "Mean centered final Value: " << mean_final_value_centered  << " , " << mean_final_value_centered- final_value_centered_ci.first<< endl;
        cout << "95% Confidence Interval for centered final Value: [" <<  final_value_centered_ci.first << ", " <<  final_value_centered_ci.second << "]" << endl;
        
        cout << "---------------DETAILS------------------"<< endl;
    
       // Calculate and display the average and confidence interval for total values
        double mean_total_value = compute_mean(total_values);
        pair<double, double> total_value_ci = compute_confidence_interval(total_values);
    
        cout << "Mean scaled total Value: " << mean_total_value/ sqrt(n)  << " , " << mean_total_value/ sqrt(n)-total_value_ci.first/ sqrt(n)<< endl;
        //cout << "95% Confidence Interval for scaled Total Value: [" << total_value_ci.first/ sqrt(n) << ", " << total_value_ci.second/ sqrt(n) << "]" << endl;
        
        //cout << "------------------------------------------"<< endl;
        // Calculate and display the average and confidence interval for matching values
        double mean_matching_value = compute_mean(matching_values);
        pair<double, double> matching_value_ci = compute_confidence_interval(matching_values);
        cout << "Mean scaled Matching Value: " << mean_matching_value/ sqrt(n) << " , " << mean_matching_value/ sqrt(n)-matching_value_ci.first/ sqrt(n)<< endl;
        //cout << "95% Confidence Interval for scaled Matching Value: [" << matching_value_ci.first/ sqrt(n) << ", " << matching_value_ci.second/ sqrt(n) << "]" << endl;
        
        //cout << "------------------------------------------"<< endl;
        // Calculate and display the average and confidence interval for holding costs
        double mean_holding_cost = compute_mean(holding_costs);
        pair<double, double> holding_cost_ci = compute_confidence_interval(holding_costs);
    

        cout << "Mean scaled Holding Cost: " << mean_holding_cost/ sqrt(n) << " , " << mean_holding_cost/ sqrt(n)-holding_cost_ci.first/ sqrt(n)<< endl;
        //cout << "95% Confidence Interval for scaled Holding Cost: [" << holding_cost_ci.first/ sqrt(n) << ", " << holding_cost_ci.second/ sqrt(n) << "]" << endl;
        //cout << "------------------------------------------"<< endl;
        // Calculate and display the average and confidence interval for reneging costs
        double mean_reneging_cost = compute_mean(reneging_costs);
        pair<double, double> reneging_cost_ci = compute_confidence_interval(reneging_costs);
    
        cout << "Mean scaled Reneging Cost: " << mean_reneging_cost/ sqrt(n) << " , " << mean_reneging_cost/ sqrt(n)-reneging_cost_ci.first/ sqrt(n)<< endl;
        //cout << "95% Confidence Interval for scaled Reneging Cost: [" << reneging_cost_ci.first/ sqrt(n) << ", " << reneging_cost_ci.second/ sqrt(n) << "]" << endl;

        //cout << "------------------------------------------"<< endl;
        double mean_nd_total_values = compute_mean(nd_total_values);
        pair<double, double> nd_total_values_ci = compute_confidence_interval(nd_total_values);
    
        double nd_scale =  exp(r*(- Horizon_t))/(r*sqrt(n)*(Horizon_t-T_0));
        //cout<<"nd_scale: " << nd_scale<<endl;
        cout << "Mean scaled nd_total_values: " << mean_nd_total_values * nd_scale  << " , " << mean_nd_total_values* nd_scale -nd_total_values_ci.first * nd_scale<< endl;       
        cout << "------------------------------------------"<< endl;
    
         cout << "aveMatchCount: " << endl;
        for (int i = 0; i < aveMatchCount.size(); ++i) {
            for (int j = 0; j < aveMatchCount[i].size(); ++j){
                cout << aveMatchCount[i][j];
                cout << ", ";
            }
            cout << endl;
        }
         cout << "aveMatchCountNeg: " << endl;
        for (int i = 0; i < aveMatchCountNeg.size(); ++i) {
            for (int j = 0; j < aveMatchCountNeg[i].size(); ++j){
                cout << aveMatchCountNeg[i][j];
                cout << ", ";
            }
            cout << endl;
        }
    
        cout << "dynamic count: " << static_cast<double>(dynamic_count/num_simulations) << endl;
        cout << "static count: " << static_cast<double>(static_count/num_simulations) << endl;
        // // record queue
        // cout << "queue record: " << endl;
        // cout << "[" ;
        // for (int i = 0; i < I; ++i) {
        //     cout << "[" ;
        //     for (int j = 0; j < queueRecord[0].size()-1; ++j){
        //         cout << queueRecord[i][j] << ",";
        //     }
        //     cout << queueRecord[i][queueRecord[0].size()-1] << "],";
        // }
        // cout << " ]" << endl;
    
        return 0;
    }