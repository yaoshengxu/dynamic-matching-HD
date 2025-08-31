// 24-D (II) model discrete-review policys
#include <iostream>
#include <fstream>
#include <vector>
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
using namespace std;

int num_simulations = 30;
// Global constants and variables input 
double Horizon_t =1000;
double n = 100; 

double T_0 = Horizon_t * 0.8;   // time after which is considered as steady-state

string policy = "staticPriority";
double l = 0.005;    //review interval

bool showstep = false;       // print steps for debugging
// double s = 10000;   // record queue every s time units
double rho = 1;  // sysgtem load
double r = 0.01;   // interest rate
const double INF = numeric_limits<double>::infinity();
int I;  // total number of classes
int J; // total number of activities 

// manually setup for stability
int L = 12;  // number of first classes
const int consI = 24; // equal to I 
//int num_basic = 20;  //number of basic activities

vector<double> arrivalRates = {3.0, 2.0, 3.0, 4.0, 3.0, 2.0, 3.0, 4.0, 3.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 3.0, 4.0, 3.0, 2.0, 3.0, 4.0, 3.0, 2.0, 3.0}; // Interarrival rates
vector<double> renegeRates = {0.094, 0.146, 0.061, 0.177, 0.082, 0.143, 0.053, 0.049, 0.163, 0.1, 0.083, 0.146, 0.193, 0.062, 0.141, 0.104, 0.146, 0.2, 0.041, 0.151, 0.094, 0.142, 0.174, 0.03}; // Reneging rates gamma
vector<double> renegeCost = {7.1, 18.2, 11.9, 10.9, 4.2, 4.9, 0.6, 15.7, 11.1, 7.4, 19.8, 9.2, 5.6, 16.3, 11.5, 16.4, 6.5, 8.9, 16.0, 9.1, 13.8, 15.1, 11.3, 13.1}; // Reneging cost a
vector<double> v = {2.0, 4.0, 8.0, 9.0, 8.0, 4.0, 2.0, 2.0, 4.0, 8.0, 9.0, 8.0, 4.0, 2.0, 2.0, 4.0, 8.0, 9.0, 8.0, 4.0, 2.0, 2, 2, 2, 2.0, 4.0, 2.0, 6.0, 2.0, 2.0, 4.0, 2.0, 2.0, 4.0, 2.0, 6.0, 2.0, 2.0, 4.0, 2.0, 2.0, 4.0, 2.0, 6.0, 2.0, 2.0, 4.0, 2.0};  // Matching value
vector<double> h = {11.2, 12.9, 9.6, 3.5, 0.0, 19.5, 11.4, 1.3, 8.0, 0.9, 15.3, 19.6, 2.0, 1.0, 0.6, 10.2, 15.6, 3.9, 3.8, 14.2, 19.6, 18.8, 12.8, 18.4}; // Holding cost
vector<double> x = {3.0, 1.0, 1.0, 2.0, 1.0, 1.0, 3.0, 3.0, 1.0, 1.0, 2.0, 1.0, 1.0, 3.0, 3.0, 1.0, 1.0, 2.0, 1.0, 1.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; // optimal solution 

int num_basic = std::count_if(x.begin(), x.end(), [](double val) {
    return std::fabs(val) > 1e-8;
});
double spp_value = 0; 
double T = 0, last_T = 0, cumHoldingCost = 0, cumMatchValue = 0, cumRenegeCost = 0; 
double ndCumHoldingCost = 0, ndCumMatchValue = 0, ndCumRenegeCost = 0;
vector<int> N, M, D; // Customers generated, exited, and average system time
vector<vector<int>> N_neo; // record number of matches 
vector<vector<double>> aveMatchCount; // average recorded number of matches 
vector<vector<int>> matchMap; 
vector<vector<int>> matchMapBasic;
vector<vector<int>> matchOrder;
vector<vector<double>> matchValue;
vector<unordered_map<int, double>> matchValueMap; // for our policy, map from participant classes to matching values
vector<vector<int>> joinClass;
vector<vector<double>> renegeTimeList;  // Assuming renegeTimeList is a vector of vectors for reneging feature
//column => left classes, row => priority order round 
vector<vector<vector<int>>> staticPriorityList = {
    {{12}, {}, {}, {15}, {16}, {}, {}, {19}, {20}, {}, {}, {23}},
    {{}, {12}, {}, {14}, {}, {16}, {}, {18}, {}, {20}, {}, {22}},
    {{}, {13}, {14}, {}, {}, {17}, {18}, {}, {}, {21}, {22}, {}},
    {{}, {}, {13}, {}, {}, {}, {17}, {}, {}, {}, {21}, {}},
    {{14}, {}, {17}, {}, {}, {}, {21}, {}, {}, {}, {13}, {}},
    {{13}, {14}, {12}, {}, {17}, {}, {}, {}, {}, {}, {}, {}},
    {{15}, {}, {}, {13}, {18}, {19}, {}, {}, {}, {}, {}, {}},
    {{}, {15}, {}, {}, {19}, {18}, {16}, {}, {}, {}, {}, {}},
    {{}, {}, {15}, {}, {}, {}, {19}, {17}, {21}, {}, {}, {}},
    {{}, {}, {}, {}, {}, {}, {}, {}, {22}, {23}, {20}, {21}},
    {{}, {}, {}, {}, {}, {}, {}, {}, {23}, {22}, {}, {}},
    {{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {23}, {}}
};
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
void renegeClockTick(int k, mt19937& generator, vector<vector<double>>& renegeTimeList){
    // record the next reneging time 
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


bool reviewTimeCheck() {
    // Using integer division to replicate the behavior of floor(T / l)
    if (static_cast<int>(T / l) != static_cast<int>(last_T / l)) {
        return true;
    }
    return false;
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

// discrete review priority matching
void staticPriorityMatching(vector<vector<double>>& renegeTimeList, mt19937& generator) {
    for (int i = 0; i<staticPriorityList.size(); ++i){    //priority set
        for (int j = 0; j<staticPriorityList[0].size(); ++j){    //within same priority
            int customerType = Customers[j].getType();  // Get the type of the current customer
            int customerQ = Queues[customerType].getSize();
            if (customerQ == 0) {
                continue;
            }

            if (staticPriorityList[i][j].size() == 0){
                continue;
            }

            int matchCustomerType = staticPriorityList[i][j][0];
            int matchCustomerQ = Queues[matchCustomerType].getSize();

            if (matchCustomerQ > 0) {
                int numMatching = min(customerQ, matchCustomerQ);
                for (int k = 0; k<numMatching; ++k) {

                    if (showstep){
                    cout << "Matching class " << customerType + 1 << " and " << matchCustomerType + 1 << endl;
                    }
                    cumMatchValue += matchValueMap[customerType][matchCustomerType] * exp(-static_cast<int>(T/l)*l* r);
                    if (T>T_0){
                    ndCumMatchValue += matchValueMap[customerType][matchCustomerType];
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
                    N_neo[customerType][matchCustomerType-L] ++;
                    if (showstep) {
                        printQueueLengths(N, M, I);
                    }

                }
            }
        }
        // no any possible matching, ending the loop  
        int sum1 = 0; int sum2 = 0;
        for (int i = 0; i < I; ++i) {
            sum1 += (N[i] - M[i]);
            if (i > L-1) {
                sum2 += (N[i] - M[i]);
            }
        }

        if (sum1 < 2 || sum2 == 0){
            break;
        }
    }
}



// Simulation function
tuple<double, double, double, double, double, double> simulate(double timeHorizon, string policy, mt19937& generator) {
    vector<vector<double>> renegeTimeList;  // Assuming renegeTimeList is a vector of vectors for reneging feature
    renegeTimeList.resize(I); 

    while (T < timeHorizon) {
        int nextEventIndex = nextEvent();
        //cout << "Next event index: " << nextEventIndex << endl;
        //recordQueue();
        if (nextEventIndex == -1) {  // System is empty
            vector<double> firstArrivalTime(I, 0);
            for (int i = 0; i < I; ++i) {
                clockTick(i, generator, renegeTimeList);
                firstArrivalTime[i] = q[i].second;
                if (showstep){
                cout << "firstArrivalTime: " << firstArrivalTime[i] << endl;
                }
            }
                    

            int firstEventIndex = min_element(firstArrivalTime.begin(), firstArrivalTime.end()) - firstArrivalTime.begin();
            CUSTOMER customer = q[firstEventIndex].first;
            int customerType = customer.getType();
            Queues[customerType].joinQueue(customer);
            renegeTimeList[customerType].push_back(q[firstEventIndex].first.getRenege());
            // after adding new reneging time, decide which one is the next possible leaving customer
            renegeClockTick(customerType, generator, renegeTimeList); 
            eventComplete(customerType);
            if (showstep){
                cout << "Current time: " << T << endl;
            }
            double deltaT = T - last_T;

            for (int i = 0; i < I; ++i) {
                cumHoldingCost += h[i] * 1/r * (-exp(-r*T)+exp(-r*last_T)) * (N[i] - M[i]);  
                if (T>T_0){
                    ndCumHoldingCost += h[i] * (N[i] - M[i]) * deltaT;
                }
            }

            N[customerType]++;
            if (showstep){
                cout << "class "<< customerType << " arrival" << endl;                
                printQueueLengths(N, M, I);
            }
            clockTick(customerType, generator, renegeTimeList);

        } else if (nextEventIndex < I) {  // Next event is an arrival
            CUSTOMER customer = q[nextEventIndex].first;
            int customerType = customer.getType();
            renegeTimeList[customerType].push_back(q[nextEventIndex].first.getRenege());
            // after adding new reneging time, decide which one is the next possible leaving customer
            renegeClockTick(customerType, generator, renegeTimeList); 
            eventComplete(nextEventIndex);
            if (showstep){
                cout << "Current time: " << T << endl;
            }
            double deltaT = T - last_T;
            //cout << "deltaT: "<< deltaT << endl;
            if (deltaT <0){
                cout << "arrival error" << endl;
            }
            // Match with discrete Review priority policy
            if (policy == "staticPriority") {
                if (reviewTimeCheck()){
                    int sum1 = 0;

                    for (int i = 0; i < I; ++i) {
                    cumHoldingCost += h[i] * (N[i] - M[i]) * 1/r * (-exp(-static_cast<int>(T/l)*l * r)+exp(-r*last_T));
                        if (T>T_0){
                            ndCumHoldingCost += h[i] * (N[i] - M[i]) * (static_cast<int>(T/l)*l-last_T);
                            }
                    sum1 += (N[i] - M[i]);
                    }

                    //cout << "holding time before: " << (static_cast<int>(T/l)*l-last_T) <<endl;
                    if (sum1 >=2 ){
                        //cout << "Start matching: " << endl;
                        staticPriorityMatching(renegeTimeList, generator);
                        //cout << "End matching: " << endl;
                    }

                    for (int i = 0; i < I; ++i) {
                        cumHoldingCost += h[i] * (N[i] - M[i]) * 1/r * (-exp(-r*T)+exp(-static_cast<int>(T/l)*l* r));
                        if (T>T_0){
                            ndCumHoldingCost += h[i] * (N[i] - M[i]) * (T-static_cast<int>(T/l)*l);
                            } 
                    }                    
                    if (showstep){
                    cout << "holding time after: " << (T-static_cast<int>(T/l)*l) <<endl;
                    printQueueLengths(N, M, I);
                    }
                } else {

                    for (int i = 0; i < I; ++i) {
                        cumHoldingCost += h[i] * (N[i] - M[i]) * 1/r * (-exp(-r*T)+exp(-r*last_T));
                        if (T>T_0){
                            ndCumHoldingCost += h[i] * (N[i] - M[i]) * deltaT;
                        }
                }
                    if (showstep){
                    cout << "holding time nothing happened: " << (T-static_cast<int>(T/l)*l) <<endl;
                    }
                }    
            } 
            
            Queues[customerType].joinQueue(customer);
            N[customerType]++;

            if (showstep){
                cout << "class "<< customerType << " arrival" << endl;
                printQueueLengths(N, M, I);
            }
            clockTick(customerType, generator, renegeTimeList);

        } else { // Next event is an renege
            //cout << "Next event index: " << nextEventIndex << endl;       
            int customerType = nextEventIndex - I;
            int trackMatchBeforeReneging = N[customerType] - M[customerType];    //match could have happend before the reneging
            eventComplete(nextEventIndex);    
            //cout << "Current time: " << T << endl;
            double deltaT = T - last_T;
            if (deltaT <0){
                cout << "RENEGE has happend!!" << endl;
                cout << "Last time: " << last_T << endl;
                cout << "Current time: " << T << endl;
            }
            // Match with discrete Review priority policy
            if (policy == "staticPriority") {
                if (reviewTimeCheck()){
                    int sum1 = 0;
                    for (int i = 0; i < I; ++i) {
                        cumHoldingCost += h[i] * (N[i] - M[i]) * 1/r * (-exp(-static_cast<int>(T/l)*l * r)+exp(-r*last_T));
                        if (T>T_0){
                            ndCumHoldingCost += h[i] * (N[i] - M[i]) * (static_cast<int>(T/l)*l-last_T);
                            }
                        sum1 += (N[i] - M[i]);
                    }
                    if (showstep){
                        cout << "holding time before: " << (static_cast<int>(T/l)*l-last_T) <<endl;
                        printQueueLengths(N, M, I);
                    }
                    if (sum1 >=2 ){
                        //cout << "Start reneging matching: " << endl;
                        staticPriorityMatching(renegeTimeList, generator);
                        //cout << "End reneging matching: " << endl;
                    }

                    for (int i = 0; i < I; ++i) {
                        cumHoldingCost += h[i] * (N[i] - M[i]) * 1/r * (-exp(-r*T)+exp(-static_cast<int>(T/l)*l* r));
                        if (T>T_0){
                            ndCumHoldingCost += h[i] * (N[i] - M[i]) * (T-static_cast<int>(T/l)*l);
                        } 
                    } 
                    if (showstep){
                    cout << "holding time after: " << (T-static_cast<int>(T/l)*l) <<endl;
                    printQueueLengths(N, M, I);
                    }                      

                } 
                else {
                    for (int i = 0; i < I; ++i) {
                        cumHoldingCost += h[i] * (N[i] - M[i]) * 1/r * (-exp(-r*T)+exp(-r*last_T));
                        if (T>T_0){
                        ndCumHoldingCost += h[i] * (N[i] - M[i]) * deltaT;
                        }
                    }
                    if (showstep){
                        cout << "holding time nothing happened: " << (T-static_cast<int>(T/l)*l) <<endl;
                    }
                }
                
            } 

            if (trackMatchBeforeReneging ==  N[customerType] - M[customerType]){  //the reneging one hasn't been matched before leaving
                // Pop the earliest reneging time from customer queues
                auto min_it = min_element(renegeTimeList[customerType].begin(), renegeTimeList[customerType].end());

                // Compute the index of the minimum element
                int min_index = distance(renegeTimeList[customerType].begin(), min_it);

                // Erase the element at min_index in both renegeTimeList and arrivalTimeList
                renegeTimeList[customerType].erase(renegeTimeList[customerType].begin() + min_index);
                cumRenegeCost += renegeCost[customerType] * exp(-T* r);
                if (T>T_0){
                    ndCumRenegeCost += renegeCost[customerType];
                }

                if (showstep){
                    printQueueLengths(N, M, I);
                }
                //update who will be the next
                renegeClockTick(customerType, generator, renegeTimeList); 
                Queues[customerType].commitQueue();
                M[customerType]++;
                if (showstep){
                cout << "Class " << customerType + 1 << " reneges **************************"<< endl;
                printQueueLengths(N, M, I);
                }
            }
            else {//cout << "the one reneging has been matched" <<endl; 
            }
        }
    }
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
        q.clear();
        Queues.clear();
        Customers.clear();
        // Continue with simulation-specific variables
        //srand(time(0) + sim);  // Use `sim` to generate different seeds for each simulation
        cout << "Simulation " << sim + 1 << endl;

        // Initialize simulation parameters
        I = arrivalRates.size();
        N.resize(I, 0);  // Reinitialize to zero based on the size `I`
        M.resize(I, 0);  // Reinitialize to zero based on the size `I`
        D.resize(I, 0);  // Reinitialize to zero based on the size `I`
        N_neo.resize(L, vector<int>(I - L, 0));  // Reinitialize based on `L` and `I`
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
        holding_costs[sim] = holding_cost;
        matching_values[sim] = matching_value;
        reneging_costs[sim] = reneging_cost;
        total_values[sim] = matching_value - holding_cost - reneging_cost;

        nd_holding_costs[sim] = nd_holding_cost;
        nd_matching_values[sim] = nd_matching_value;
        nd_reneging_costs[sim] = nd_reneging_cost;
        nd_total_values[sim] = nd_matching_value - nd_holding_cost - nd_reneging_cost;

        final_values_centered[sim] = spp_value - total_values[sim] / sqrt(n) - nd_total_values[sim] * exp(r*(- Horizon_t))/(r*sqrt(n)*(Horizon_t-T_0));
        
    for (int i = 0; i < N_neo.size(); ++i) {
        for (int j = 0; j < N_neo[i].size(); ++j){
            aveMatchCount[i][j] +=  static_cast<double>(N_neo[i][j])/num_simulations;
        }
    }
    }
    cout << "------------------------------------------"<< endl;
    cout << "scaled_spp_value"<< spp_value << endl;
    cout <<" Policy: " << policy << endl;
    cout << "Review interval: " << l << endl;        cout << fixed << setprecision(2);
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

    return 0;
}